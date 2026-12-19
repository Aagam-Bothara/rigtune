"""A seed command (a user's own, or a model's published recipe) read into rigtune's settings (rigtune.seed)."""

from __future__ import annotations

import pytest

from rigtune.models import Config
from rigtune.seed import parse_command

# vLLM's recipe for Inkling-2-Mini on an H100 (recipes/models/thinkingmachines/Inkling-2-Mini.yaml, read 23 Nov 2026),
# as the recipe prints it, with its line continuations.
INKLING_RECIPE = """vllm serve thinkingmachines/Inkling-2-Mini \\
  --tensor-parallel-size 1 \\
  --reasoning-parser inkling \\
  --max-model-len 262144 \\
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'"""


def test_the_inkling_recipe_is_read_into_the_settings_rigtune_tunes():
    seed = parse_command(INKLING_RECIPE)
    assert (seed.engine, seed.model) == ("vllm", "thinkingmachines/Inkling-2-Mini")
    assert seed.fields == {"tp": 1, "ctx": 262144, "spec_decode": "dspark:7"}  # the checkpoint's own drafter
    assert seed.extra == {"reasoning_parser": "inkling"}  # changes how replies are split, not speed: passed through
    assert any("draft_sample_method" in n for n in seed.notes)  # rigtune sets the drafter's sampling itself
    # No quant: the checkpoint's own (NVFP4) is the model's to say. The rest builds a Config.
    Config(backend=seed.engine, quant="ckpt-nvfp4", **seed.fields, extra=seed.extra)


@pytest.mark.parametrize("command", [
    "vllm serve m --max-num-seqs=64 --gpu-memory-utilization=0.9",
    "vllm serve m --max-num-seqs 64 --gpu-memory-utilization 0.9",
    "python -m vllm.entrypoints.openai.api_server --model m --max-num-seqs 64 --gpu-memory-utilization 0.9",
])
def test_flags_are_read_with_or_without_an_equals_sign_and_either_entry_point(command):
    seed = parse_command(command)
    assert (seed.model, seed.fields) == ("m", {"batch": 64, "gpu_memory_utilization": 0.9})


def test_vllm_s_dotted_form_reads_as_the_json_it_stands_for():
    dotted = parse_command("vllm serve m --speculative-config.method mtp --speculative-config.num_speculative_tokens 3")
    assert dotted.fields["spec_decode"] == "mtp:3"


@pytest.mark.parametrize("conf, spec", [
    ('{"method":"ngram","num_speculative_tokens":4}', "ngram:4"),
    ('{"method":"ngram_gpu","num_speculative_tokens":5}', "ngram_gpu:5"),
    ('{"method":"suffix","num_speculative_tokens":24}', "suffix:24"),
    ('{"method":"mtp","num_speculative_tokens":2}', "mtp:2"),
    ('{"method":"eagle3","model":"AngelSlim/Qwen3-8B_eagle3","num_speculative_tokens":6}',
     "eagle3:AngelSlim/Qwen3-8B_eagle3:6"),
    ('{"method":"dspark","model":"deepseek-ai/dspark_qwen3_8b_block7","num_speculative_tokens":7}',
     "dspark:deepseek-ai/dspark_qwen3_8b_block7:7"),
    ('{"method":"draft_model","model":"Qwen/Qwen3-0.6B","num_speculative_tokens":5}', "draft:Qwen/Qwen3-0.6B:5"),
])
def test_each_drafter_vllm_names_becomes_rigtune_s_spec(conf, spec):
    assert parse_command(f"vllm serve m --speculative-config '{conf}'").fields["spec_decode"] == spec


def test_settings_rigtune_launches_its_own_way_are_noted_not_silently_dropped():
    seed = parse_command("vllm serve m --host 0.0.0.0 --port 9000 --api-key s3cr3t-key --enforce-eager "
                         "--speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":4,"
                         "\"prompt_lookup_min\":3,\"prompt_lookup_max\":5}'")
    assert seed.extra == {"enforce_eager": True}
    assert "s3cr3t" not in " ".join(seed.notes)  # the key is never echoed
    for word in ("--host", "--port", "--api-key", "lookup (3-5)"):
        assert any(word in n for n in seed.notes), word


@pytest.mark.parametrize("command, why", [
    ("llama-server -m m.gguf", "not a vLLM or SGLang"),
    ("vllm serve", "names no model"),
    ("vllm serve m --max-num-seqs lots", "whole number"),
    ("vllm serve m --speculative-config '{\"method\":\"mtp\"}'", "num_speculative_tokens"),
    ("vllm serve m --speculative-config '{\"method\":\"dflash\",\"num_speculative_tokens\":7}'", "names its model"),
    ("vllm serve m --speculative-config not-json", "not JSON"),
    ("vllm serve m stray", "unexpected argument"),
])
def test_a_command_rigtune_cannot_read_says_why(command, why):
    with pytest.raises(ValueError, match=why):
        parse_command(command)


def test_vllm_s_short_flags_and_dtype():
    seed = parse_command("vllm serve m -tp 2 --dtype bfloat16 --kv-cache-dtype fp8 --no-enable-prefix-caching")
    assert seed.fields == {"tp": 2, "quant": "bf16", "kv_dtype": "fp8", "prefix_cache": False}
    # --quantization wins over --dtype, whichever comes first.
    assert parse_command("vllm serve m --quantization fp8 --dtype bfloat16").fields["quant"] == "fp8"


def test_sglang_s_command_is_read_with_its_own_names():
    seed = parse_command("python -m sglang.launch_server --model-path Qwen/Qwen3-8B --context-length 32768 "
                         "--max-running-requests 128 --mem-fraction-static 0.88 --chunked-prefill-size 4096 "
                         "--tp-size 1 --disable-radix-cache --speculative-algorithm EAGLE3 "
                         "--speculative-draft-model-path AngelSlim/Qwen3-8B_eagle3 --speculative-num-steps 3 "
                         "--speculative-eagle-topk 4 --speculative-num-draft-tokens 8 --enable-metrics")
    assert (seed.engine, seed.model) == ("sglang", "Qwen/Qwen3-8B")
    assert seed.fields == {"ctx": 32768, "batch": 128, "gpu_memory_utilization": 0.88, "prefill_budget": 4096,
                           "tp": 1, "prefix_cache": False, "spec_decode": "eagle3:AngelSlim/Qwen3-8B_eagle3:3"}
    assert seed.extra == {"enable_metrics": True}
    assert any("top-k 4" in n for n in seed.notes)  # rigtune drafts a chain


@pytest.mark.parametrize("flags, spec", [
    ("--speculative-algorithm NGRAM --speculative-num-draft-tokens 12", "ngram:12"),
    ("--speculative-algorithm NEXTN --speculative-num-steps 3", "mtp:3"),
    ("--speculative-algorithm EAGLE --speculative-draft-model-path Qwen/Qwen3.5-9B --speculative-num-steps 2", "mtp:2"),
    ("--speculative-algorithm DFLASH --speculative-draft-model-path z-lab/Qwen3-8B-DFlash "
     "--speculative-num-draft-tokens 16", "dflash:z-lab/Qwen3-8B-DFlash:15"),
    ("--speculative-algorithm DSPARK --speculative-draft-model-path deepseek-ai/dspark_qwen3_8b_block7 "
     "--speculative-dspark-block-size 7", "dspark:deepseek-ai/dspark_qwen3_8b_block7:7"),
    ("--speculative-algorithm STANDALONE --speculative-draft-model-path Qwen/Qwen3-0.6B --speculative-num-steps 4",
     "draft:Qwen/Qwen3-0.6B:4"),
])
def test_each_sglang_drafter_becomes_rigtune_s_spec(flags, spec):
    seed = parse_command(f"python -m sglang.launch_server --model-path Qwen/Qwen3.5-9B {flags}")
    assert seed.fields["spec_decode"] == spec


# ---------------------------------------------------------------- what the review of S1 found


def test_underscored_names_are_the_same_flags_and_cannot_override_what_rigtune_reads():
    # vLLM's parser takes --max_model_len for --max-model-len; passed through, it would override rigtune's own.
    seed = parse_command("vllm serve m --max_model_len 8192 --speculative_config '{\"method\":\"mtp\","
                         "\"num_speculative_tokens\":2}'")
    assert seed.fields == {"ctx": 8192, "spec_decode": "mtp:2"} and seed.extra == {}


def test_a_flag_missing_its_value_or_giving_one_to_a_bare_flag_is_refused():
    for command, why in [("vllm serve m -tp --max-num-seqs 8", "--tensor-parallel-size needs a value"),
                         ("vllm serve m --gpu-memory-utilization --enforce-eager", "needs a value"),
                         ("vllm serve m --enable-prefix-caching=false", "takes no value"),
                         ("vllm serve m --gpu-memory-utilization 1.5", "at most 1"),
                         ("vllm serve m --max-num-seqs 0", "1 or more")]:
        with pytest.raises(ValueError, match=why):
            parse_command(command)
    # The engine's automatic length is noted, not read as -1.
    auto = parse_command("vllm serve m --max-model-len -1")
    assert "ctx" not in auto.fields and any("automatic length" in n for n in auto.notes)


def test_other_dotted_flags_pass_through_as_json_nested_and_merged():
    import json

    seed = parse_command("vllm serve m --override-generation-config.temperature 0.6 "
                         "--hf-overrides.text_config.rope_theta 1000000")
    assert json.loads(seed.extra["override_generation_config"]) == {"temperature": 0.6}
    assert json.loads(seed.extra["hf_overrides"]) == {"text_config": {"rope_theta": 1000000}}
    # A JSON value and dotted keys for the same flag merge, the dotted keys winning (as vLLM does).
    merged = parse_command("vllm serve m --speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":2}' "
                           "--speculative-config.num_speculative_tokens 6")
    assert merged.fields["spec_decode"] == "ngram:6"


def test_a_method_vllm_would_guess_from_the_drafter_s_name_must_be_named():
    with pytest.raises(ValueError, match="names no method"):
        parse_command("vllm serve m --speculative-config '{\"model\":\"yuhuili/EAGLE3-LLaMA3.1-Instruct-8B\","
                      "\"num_speculative_tokens\":4}'")
    with pytest.raises(ValueError, match="whole number"):
        parse_command("vllm serve m --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":true}'")


def test_n_gram_lookup_left_to_vllm_is_noted_since_rigtune_launches_its_own():
    seed = parse_command("vllm serve m --speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":4}'")
    assert any("vLLM's own default" in n for n in seed.notes)
    kept = parse_command("vllm serve m --speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":4,"
                         "\"prompt_lookup_min\":2,\"prompt_lookup_max\":4}'")
    assert not kept.notes


def test_settings_the_plan_cannot_see_are_refused_and_a_stage_s_own_are_not_kept():
    for flag in ("-pp 2", "--data-parallel-size-local 2", "--cpu-offload-gb 8", "--kv-cache-memory-bytes 1000"):
        with pytest.raises(ValueError, match="does not model"):
            parse_command(f"vllm serve m {flag}")
    with pytest.raises(ValueError, match="does not model"):
        parse_command("python -m sglang.launch_server --model-path m --max-total-tokens 100000")
    seed = parse_command("vllm serve m --compilation-config.mode 3 --attention-backend FLASHINFER "
                         "--language-model-only --revision abc123")
    assert seed.extra == {} and seed.fields == {"text_only": True} and seed.revision == "abc123"
    sg = parse_command("python -m sglang.launch_server --model-path m --enable-torch-compile")
    assert sg.extra == {} and any("kernel stage" in n for n in sg.notes)


def test_secrets_are_never_kept_or_echoed():
    command = ("VLLM_API_KEY=sk-SECRET HF_TOKEN=hf_SECRET vllm serve m --hf-token hf_SECRET2 "
               "--api-key=sk-SECRET3 --max-num-seqs 8")
    seed = parse_command(command)
    text = repr(seed)
    assert "SECRET" not in text and seed.fields == {"batch": 8} and seed.extra == {}
    assert any("VLLM_API_KEY, HF_TOKEN" in n for n in seed.notes)  # names only
    for bad in ("VLLM_API_KEY=sk-SECRET llama-server -m m", "vllm serve m sk-SECRET-positional"):
        with pytest.raises(ValueError) as err:
            parse_command(bad)
        assert "SECRET" not in str(err.value)


def test_quantization_is_read_only_where_rigtune_launches_it():
    assert parse_command("vllm serve m --quantization fp8 --dtype bfloat16").fields == {"quant": "fp8"}
    awq = parse_command("vllm serve m --quantization awq")
    assert "quant" not in awq.fields and any("checkpoint's own" in n for n in awq.notes)
    for bad in ("--quantization bitsandbytes", "--dtype float32"):
        with pytest.raises(ValueError, match="not one rigtune launches"):
            parse_command(f"vllm serve m {bad}")


def test_sglang_counts_it_would_choose_itself_must_be_given():
    with pytest.raises(ValueError, match="speculative-num-draft-tokens"):
        parse_command("python -m sglang.launch_server --model-path m --speculative-algorithm DFLASH "
                      "--speculative-draft-model-path d")
    with pytest.raises(ValueError, match="speculative-num-steps"):
        parse_command("python -m sglang.launch_server --model-path m --speculative-algorithm EAGLE3 "
                      "--speculative-draft-model-path h")
    # Drafter flags with no algorithm, or with one that does not read them, are noted.
    loose = parse_command("sglang serve --model-path m --speculative-num-steps 3")
    assert "spec_decode" not in loose.fields and any("--speculative-num-steps" in n for n in loose.notes)


def test_mtp_with_a_second_model_is_an_assistant():
    seed = parse_command("vllm serve google/gemma-4-12B-it --speculative-config "
                         "'{\"method\":\"mtp\",\"model\":\"google/gemma-4-12B-it-assistant\",\"num_speculative_tokens\":1}'")
    assert seed.fields["spec_decode"] == "assist:google/gemma-4-12B-it-assistant:1"


def test_the_flags_rigtune_does_not_tune_are_said_once_by_name():
    seed = parse_command("vllm serve m --max-num-seqs 8 --chat-template t.jinja --tool-call-parser hermes "
                         "--enable-auto-tool-choice --hf_overrides.rope_theta 1000")
    said = [n for n in seed.notes if "not tuned" in n]
    assert said == ["passed to vllm unchanged, not tuned: --chat-template, --tool-call-parser, "
                    "--enable-auto-tool-choice, --hf-overrides"]
    assert not any("hermes" in n or "t.jinja" in n for n in seed.notes)  # names only, never a value
    assert not any("not tuned" in n for n in parse_command("vllm serve m --max-num-seqs 8").notes)


def test_flags_the_plan_cannot_see_are_named_together_before_any_other_reading_error():
    from rigtune.seed import Unmodelled

    with pytest.raises(Unmodelled) as exc:  # --quantization nope alone is another error; these come first
        parse_command("vllm serve m --quantization nope -pp 2 --swap-space 4 --pipeline-parallel-size=2")
    assert exc.value.why == ("--pipeline-parallel-size, --swap-space change the GPUs or the memory rigtune's plan "
                             "sizes, which it does not model")
    assert str(exc.value).endswith("remove them to seed with this command")


@pytest.mark.parametrize("flag", ["--pp-size 2", "--pipeline-parallel-size 2", "--pipeline_parallel_size=2",
                                  "--dp-size 2", "--data-parallel-size 2"])
def test_each_spelling_of_sglang_s_parallel_sizes_is_one_the_plan_cannot_see(flag):
    with pytest.raises(ValueError, match="does not model"):  # SGLang takes the long names as aliases
        parse_command(f"python -m sglang.launch_server --model-path m {flag}")


@pytest.mark.parametrize("command", [
    "vllm serve m --ssl-keyfile k.pem --ssl-certfile c.pem --ssl-keyfile-password pw-secret --enable-ssl-refresh "
    "--ssl-ciphers TLSv1",
    "python -m sglang.launch_server --model-path m --ssl_keyfile=k.pem --ssl-certfile c.pem "
    "--ssl-keyfile-password pw-secret --enable-ssl-refresh",
])
def test_a_seed_s_tls_flags_are_not_kept_since_the_engine_listens_behind_rigtune(command):
    seed = parse_command(command)
    assert seed.extra == {} and seed.fields == {}  # nothing of them reaches the launch, the key or the profile
    said = [n for n in seed.notes if "plain HTTP" in n]
    assert len(said) == len([t for t in command.split() if "ssl" in t])  # each named
    assert not any("pw-secret" in n or "k.pem" in n for n in seed.notes)


def test_sglang_s_admin_key_is_a_secret_never_kept_in_the_launch_or_the_cache_key():
    from rigtune.seed import canonical

    command = "python -m sglang.launch_server --model-path m --admin-api-key adm-secret --max-running-requests 8"
    seed = parse_command(command)
    assert seed.extra == {} and seed.fields == {"batch": 8}
    assert any("--admin-api-key is not kept (a secret)" in n for n in seed.notes)
    assert "adm-secret" not in canonical(command) and not any("adm-secret" in n for n in seed.notes)


@pytest.mark.parametrize("flag", ["watermark-key", "watermark-key-b", "watermark-config",
                                  "hicache-storage-backend-extra-config", "unified-cache-external-linker-config"])
def test_sglang_s_other_credentials_are_never_kept_either(flag):
    from rigtune.seed import canonical, server_flags

    command = f"python -m sglang.launch_server --model-path m --{flag} cred-secret"
    seed = parse_command(command)
    assert seed.extra == {} and "cred-secret" not in canonical(command)
    assert not any("cred-secret" in n for n in seed.notes) and any(f"--{flag} is not kept" in n for n in seed.notes)
    assert "cred-secret" not in server_flags(command.split())[1]  # nor in the seed a drop-in hands to serve


@pytest.mark.parametrize("command, full", [
    ("vllm serve m --api-k sk-secret", "--api-key"),  # a secret that would have been kept
    ("python -m sglang.launch_server --model-path m --admin-api adm-secret", "--admin-api-key"),
    ("python -m sglang.launch_server --model-path m --dp 2", "--dp-size"),  # a layout the plan cannot see
    ("vllm serve m --pipeline-parallel 2", "--pipeline-parallel-size"),
    ("vllm serve m --served-model q", "--served-model-name"),
    ("vllm serve m --trust-remote --max-num-seqs 8", "--trust-remote-code"),  # would take --max-num-seqs as its value
    ("vllm serve m --max_model 8192", "--max-model-len"),
    ("vllm serve m --por=9000", "--port"),
])
def test_a_flag_cut_short_is_refused_by_name_since_the_engine_would_take_it(command, full):
    from rigtune.seed import server_flags

    for read in (parse_command, lambda c: server_flags(c.split())):
        with pytest.raises(ValueError, match="is short for a flag rigtune reads") as exc:
            read(command)
        assert f"({full})" in str(exc.value) and "secret" not in str(exc.value)


def test_a_flag_that_is_whole_is_not_taken_for_another_cut_short():
    # --tp is SGLang's own flag and the start of --tp-size; --model of --model-path; --token of nothing longer.
    seed = parse_command("python -m sglang.launch_server --model m --tp 2 --tokenizer-path t --enable-metrics")
    assert seed.fields == {"tp": 2} and seed.extra == {"tokenizer_path": "t", "enable_metrics": True}
    assert parse_command("vllm serve m --seed 7 --block-size 32").extra == {"seed": "7", "block_size": "32"}


@pytest.mark.parametrize("command", ["vllm serve m --config serve.yaml",
                                     "python -m sglang.launch_server --config=serve.yaml --model-path m"])
def test_a_command_whose_settings_are_in_a_file_is_refused_since_rigtune_would_not_see_them(command):
    with pytest.raises(ValueError, match="--config: the command's settings are in a file"):
        parse_command(command)


def test_sglang_s_hierarchical_cache_switch_takes_no_value_and_is_the_kv_tier_stage_s():
    seed = parse_command("python -m sglang.launch_server --model-path m --enable-hierarchical-cache "
                         "--hicache-ratio 2.0 --max-running-requests 8")
    assert seed.fields == {"batch": 8} and seed.extra == {}  # it did not take --hicache-ratio as its value
    assert sum("is not kept: rigtune sets it itself" in n for n in seed.notes) == 2


def test_a_flag_one_engine_has_is_not_taken_for_the_other_s_secret_or_its_short_form():
    # vLLM's --watermark and --watermark-config are its own: pass-through, not SGLang's watermark keys.
    seed = parse_command("vllm serve m --watermark 0.02 --watermark-config w.json")
    assert seed.extra == {"watermark": "0.02", "watermark_config": "w.json"}


def test_sglang_s_other_names_for_flags_rigtune_reads_are_read_as_them():
    seed = parse_command("python -m sglang.launch_server --model-path m --speculative-algorithm STANDALONE "
                         "--speculative-draft-model Qwen/Qwen3-0.6B --speculative-num-steps 4 --enable-hicache")
    assert seed.fields["spec_decode"] == "draft:Qwen/Qwen3-0.6B:4" and seed.extra == {}
    assert any("--enable-hierarchical-cache is not kept" in n for n in seed.notes)


@pytest.mark.parametrize("command, why", [
    ("vllm serve m -- --max-num-seqs 8", "not a --flag"),
    ("vllm serve m --data-parallel-size-local 2", "does not model"),
    ("vllm serve m --data-parallel-rank 1", "does not model"),
])
def test_a_bare_double_dash_and_vllm_s_other_data_parallel_flags_are_refused_for_what_they_are(command, why):
    with pytest.raises(ValueError, match=why):
        parse_command(command)
