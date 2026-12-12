#include "gguf.h"
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: LoRA training

#include <cinttypes>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267)  // possible loss of data
#endif

// wllm: optimizer-state checkpoints (--save-every N, --resume FILE)
static int64_t     g_save_every   = 0;   // datapoints
static int64_t     g_ubatch_per_dp = 1;  // ubatches per datapoint (n_ctx / n_ubatch)
static unsigned    g_epoch        = 0;
static std::string g_state_file;

static void callback_train_save(bool train, ggml_opt_context_t opt_ctx, ggml_opt_dataset_t dataset, ggml_opt_result_t result,
                                int64_t ibatch, int64_t ibatch_max, int64_t t_start_us) {
    ggml_opt_epoch_callback_progress_bar(train, opt_ctx, dataset, result, ibatch, ibatch_max, t_start_us);
    if (!train || g_save_every <= 0 || ibatch % g_ubatch_per_dp != 0) {
        return;
    }
    const int64_t idata = ibatch / g_ubatch_per_dp;   // datapoints of this epoch done
    if (idata % g_save_every != 0) {
        return;
    }
    const char *  keys[2] = { "epoch", "idata" };
    const int64_t vals[2] = { (int64_t) g_epoch, idata };
    if (!ggml_opt_state_save(opt_ctx, g_state_file.c_str(), /*with_params =*/ true, keys, vals, 2)) {
        fprintf(stderr, "\n%s: optimizer state not saved at datapoint %" PRId64 "\n", __func__, idata);
    }
}

static int64_t state_kv_i64(const std::string & fname, const char * key, int64_t def) {
    struct gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(fname.c_str(), gp);
    if (!g) {
        return def;
    }
    const int64_t id = gguf_find_key(g, (std::string("opt.kv.") + key).c_str());
    const int64_t v = id < 0 ? def : gguf_get_val_i64(g, id);
    gguf_free(g);
    return v;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.escape = false;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_FINETUNE)) {
        return 1;
    }

    const bool train_lora = params.lora_train_rank > 0;
    if (train_lora) {
        // the backward pass reads the frozen weights through OUT_PROD, which repacked layouts do not support
        params.no_extra_bufts = true;
    } else if (params.load_mode != LLAMA_LOAD_MODE_NONE) {
        LOG_INF("%s: forcing load_mode = none to enable writable pointers to the weights\n", __func__);
        params.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    if (params.cache_type_k != GGML_TYPE_F32) {
        LOG_INF("%s: force changing k cache type to f32 due to a lack of f16 support for OUT_PROD\n", __func__);
        params.cache_type_k = GGML_TYPE_F32;
    }
    if (params.cache_type_v != GGML_TYPE_F32) {
        LOG_INF("%s: force changing v cache type to f32 due to a lack of f16 support for OUT_PROD\n", __func__);
        params.cache_type_v = GGML_TYPE_F32;
    }

    llama_backend_init();
    llama_numa_init(params.numa);
    // load the model and apply lora adapter, if any
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == NULL) {
        LOG_ERR("%s: unable to load model\n", __func__);
        return 1;
    }

    // print system information
    {
        LOG_INF("\n");
        LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    }

    llama_adapter_lora * adapter = nullptr;
    if (train_lora) {
        const llama_adapter_lora_train_params lparams = {
            /*rank    =*/ params.lora_train_rank,
            /*alpha   =*/ params.lora_train_alpha,
            /*targets =*/ params.lora_train_targets.empty() ? nullptr : params.lora_train_targets.c_str(),
            /*seed    =*/ params.sampling.seed,
        };
        adapter = llama_adapter_lora_init_trainable(model, lparams);
        if (!adapter) {
            LOG_ERR("%s: unable to create the LoRA adapter\n", __func__);
            return 1;
        }
        float scale = 1.0f;
        llama_set_adapters_lora(ctx, &adapter, 1, &scale);
    }

    std::vector<llama_token> tokens  = common_tokenize(ctx, params.prompt, true);
    ggml_opt_dataset_t       dataset = common_opt_dataset_init(ctx, tokens, llama_n_ctx(ctx) / 2);

    struct lr_opt & lr = params.lr;
    LOG_INF("-optimizer %s -lr0 %.2g -wd %.2g -lr-min %.2g -min-epochs %.2g -epochs %d -period %.2g -val %.2g\n",
            ggml_opt_optimizer_name(params.optimizer), (double) lr.lr0, (double) lr.wd, (double) lr.lr_min, (double) lr.decay_epochs,
            (unsigned) lr.epochs, (double) params.n_batch / params.n_ubatch, (double) params.val_split);

    struct llama_opt_params lopt_params{
        /*n_ctx_train     =*/0,
        /*param_filter    =*/train_lora ? llama_opt_param_filter_lora : llama_opt_param_filter_all,
        /*param_filter_ud =*/nullptr,
        /*get_opt_pars    =*/common_opt_lr_pars,
        /*get_opt_pars_ud =*/&params.lr,
        /*optimizer_type  =*/params.optimizer,
    };
    llama_opt_init(ctx, model, lopt_params);

    const int64_t idata_split = ggml_opt_dataset_ndata(dataset) * (1.0f - params.val_split);

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_eval  = ggml_opt_result_init();

    g_save_every    = params.opt_save_every;
    g_ubatch_per_dp = std::max<int64_t>(1, llama_n_ctx(ctx) / params.n_ubatch);
    g_state_file    = !params.opt_state_file.empty() ? params.opt_state_file
                    : (params.out_file.empty() ? std::string(train_lora ? "lora-adapter.gguf" : "model-finetuned.gguf") : params.out_file) + ".opt.gguf";
    unsigned epoch0 = 0;
    if (!params.opt_resume.empty()) {
        if (!llama_opt_state_load(ctx, params.opt_resume.c_str())) {
            LOG_ERR("%s: cannot read optimizer state %s\n", __func__, params.opt_resume.c_str());
            return 1;
        }
        epoch0 = (unsigned) state_kv_i64(params.opt_resume, "epoch", 0);
        int64_t idata0 = state_kv_i64(params.opt_resume, "idata", 0);
        if (idata0 >= idata_split) {   // the saved epoch was complete
            ++epoch0;
            idata0 = 0;
        }
        llama_opt_set_start(ctx, idata0);
        LOG_INF("%s: resuming from %s at epoch %u, datapoint %" PRId64 "\n", __func__, params.opt_resume.c_str(), epoch0, idata0);
    }

    for (lr.epoch = epoch0; lr.epoch < lr.epochs; ++lr.epoch) {
        g_epoch = lr.epoch;
        llama_opt_epoch(ctx, dataset, result_train, result_eval, idata_split,
                        callback_train_save, ggml_opt_epoch_callback_progress_bar);
        fprintf(stderr, "\n");

        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_eval);
    }
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_eval);

    if (train_lora) {
        if (!llama_adapter_lora_save(adapter, params.out_file.empty() ? "lora-adapter.gguf" : params.out_file.c_str())) {
            LOG_ERR("%s: failed to save the LoRA adapter\n", __func__);
            return 1;
        }
    } else {
        llama_model_save_to_file(model, params.out_file.c_str());
    }

    llama_backend_free();

    return 0;
}
