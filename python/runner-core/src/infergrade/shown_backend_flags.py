"""What is sent of the options that a person gave to llama.cpp or vLLM.

A result on disk records them as they were typed, so one can hold a folder of the user's account, a key, or a signed address.
No pattern finds all of those, so only what is known to be harmless is sent: an option on the lists below, and a value that
fits it. The rest is replaced. An option that is missing here is withheld, never leaked; add it when readers need it. The Hub
holds the same rule for what it shows of earlier uploads, in a file of the same name.
"""
import json
import re
from typing import Any, List

WITHHELD = "[redacted]"
# Numbers and fixed words. They take no name, folder, address or free text.
SETTINGS = frozenset("""
-t --threads -tb --threads-batch -C --cpu-mask -Cr --cpu-range --cpu-strict --prio --poll -Cb --cpu-mask-batch -Crb
--cpu-range-batch --cpu-strict-batch --prio-batch --poll-batch -c --ctx-size -n --predict --n-predict -b --batch-size -ub
--ubatch-size --keep --swa-full -fa --flash-attn --perf --no-perf -e --escape --no-escape --rope-scaling --rope-scale
--rope-freq-base --rope-freq-scale --yarn-orig-ctx --yarn-ext-factor --yarn-attn-factor --yarn-beta-slow --yarn-beta-fast
-kvo --kv-offload -nkvo --no-kv-offload --repack -nr --no-repack --no-host -ctk --cache-type-k -ctv --cache-type-v -dt
--defrag-thold --mlock --mmap --no-mmap -dio --direct-io -ndio --no-direct-io --numa -dev --device -cmoe --cpu-moe -ncmoe
--n-cpu-moe -ngl --gpu-layers --n-gpu-layers -sm --split-mode -ts --tensor-split -mg --main-gpu -fit --fit -fitt
--fit-target -fitc --fit-ctx --check-tensors --op-offload --no-op-offload --no-mmproj --log-disable --log-colors -v
--verbose --log-verbose --offline -lv --verbosity --log-verbosity --log-prefix --no-log-prefix --log-timestamps
--no-log-timestamps -s --seed --ignore-eos --temp --temperature --top-k --top-p --min-p --top-nsigma --top-n-sigma
--xtc-probability --xtc-threshold --typical --typical-p --repeat-last-n --repeat-penalty --presence-penalty
--frequency-penalty --dry-multiplier --dry-base --dry-allowed-length --dry-penalty-last-n --dynatemp-range --dynatemp-exp
--mirostat --mirostat-lr --mirostat-ent -bs --backend-sampling -td --threads-draft -tbd --threads-batch-draft -cmoed
--cpu-moe-draft -ncmoed --n-cpu-moe-draft --spec-draft-n-max --spec-draft-n-min --spec-draft-p-split --draft-p-split
--spec-draft-p-min --draft-p-min --spec-draft-device -devd --device-draft --spec-draft-ngl -ngld --gpu-layers-draft
--n-gpu-layers-draft --spec-draft-type-k -ctkd --cache-type-k-draft --spec-draft-type-v -ctvd --cache-type-v-draft
--spec-type --spec-default --draft --draft-n --draft-max --draft-min --draft-n-min -cd --ctx-size-draft -ctxcp
--ctx-checkpoints --swa-checkpoints -cms --checkpoint-min-step -cram --cache-ram -kvu --kv-unified -no-kvu
--no-kv-unified --cache-idle-slots --no-cache-idle-slots --context-shift --no-context-shift -sp --special --warmup
--no-warmup --pooling -np --parallel -cb --cont-batching -nocb --no-cont-batching --mmproj-auto --no-mmproj-auto
--mmproj-offload --no-mmproj-offload --image-min-tokens --image-max-tokens --embedding --embeddings --rerank --reranking
--port -to --timeout --threads-http --cache-prompt --no-cache-prompt --cache-reuse --metrics --props --slots --no-slots
--jinja --no-jinja --reasoning-format -rea --reasoning --reasoning-budget --reasoning-preserve --no-reasoning-preserve
--skip-chat-parsing --no-skip-chat-parsing --prefill-assistant --no-prefill-assistant -sps --slot-prompt-similarity
--lora-init-without-apply
--tensor-parallel-size --pipeline-parallel-size --data-parallel-size --max-model-len --max-num-seqs
--max-num-batched-tokens --max-logprobs --gpu-memory-utilization --kv-cache-memory-bytes --swap-space --cpu-offload-gb
--block-size --dtype --kv-cache-dtype --quantization --load-format --tokenizer-mode --enforce-eager
--enable-prefix-caching --no-enable-prefix-caching --enable-chunked-prefill --no-enable-chunked-prefill
--trust-remote-code --enable-lora --max-loras --max-lora-rank --enable-auto-tool-choice --enable-reasoning --max-tokens
""".split())
REPOSITORIES = frozenset("-hf -hfr --hf-repo -hfd -hfrd --hf-repo-draft --spec-draft-hf".split())
TENSORS = frozenset("-ot --override-tensor -otd --override-tensor-draft --spec-draft-override-tensor".split())
TEMPLATE = frozenset(["--chat-template-kwargs", "--default-chat-template-kwargs"])
# The option is shown and its value never is: files, folders, addresses, keys, names and free text. An address can name a
# private machine or carry its access in the path, so none is known to be harmless.
PRIVATE = frozenset("""
-m --model -mu --model-url -mmu --mmproj-url -hff --hf-file -hft --hf-token --lora --lora-scaled --lora-modules --control-vector --control-vector-scaled -mm
--mmproj -md --model-draft --spec-draft-model --api-key --api-key-file --ssl-key-file --ssl-cert-file --chat-template
--chat-template-file --grammar --grammar-file -j --json-schema -jf --json-schema-file --log-file --slot-save-path
--media-path --models-dir --models-preset --path --host --rpc -a --alias --served-model-name --tokenizer --download-dir
--hf-config-path --revision --speculative-config --override-kv --reasoning-parser --tool-call-parser
""".split())
OPTIONS = SETTINGS | REPOSITORIES | TENSORS | TEMPLATE | PRIVATE

_DEVICE = r"(?:cpu|(?:cuda|vulkan|metal|mtl|rocm|sycl)\d*)"
_WORD = (r"(?:[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?|0x[0-9a-f]+|on|off|auto|true|false|none|all|layer|row|tensor|linear|yarn"
         r"|distribute|isolate|numactl|mean|cls|last|rank|low|medium|high|deepseek(?:-legacy)?|i?q\d(?:_[0-9a-z]{1,2}){0,2}"
         r"|b?f(?:loat)?(?:16|32)|half|float|double|int8|fp8|awq|gptq|bitsandbytes|gguf|safetensors|slow|mistral"
         r"|draft-(?:simple|eagle3|mtp|dflash)|ngram-(?:simple|mod|map-k|map-k4v)|" + _DEVICE + ")")
_SETTING = re.compile(r"(?i)%s(?:[,/:-]%s)*" % (_WORD, _WORD))
_REPOSITORY = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*(?::[\w.-]+)?")
# `\.ffn_.*_exps\.=CPU`: the words of tensor names and the signs of a pattern, then a device.
_TENSOR = re.compile(r"(?i)(?:(?:blk|ffn|attn|exps|exp|shexp|up|down|gate|inp|norm|output|token|embd|weight|bias|per|layer"
                     r"|[kqv]|\\d)(?![a-z])|[\d_.*+?|()\[\]{},^$-]|\\\.)+=" + _DEVICE)
_TEMPLATE_KEYS = {"enable_thinking", "thinking", "reasoning_effort", "preserve_thinking", "thinking_budget"}


def _is_template_setting(value: str) -> bool:
    try:
        given = json.loads(value)
    except ValueError:
        return False
    # A key given twice would hide its first value, so the signs are counted too.
    return isinstance(given, dict) and set(given) <= _TEMPLATE_KEYS and value.count(":") == len(given) and all(
        isinstance(item, (bool, int, float)) or (isinstance(item, str) and _SETTING.fullmatch(item)) for item in given.values())


def _is_harmless(option: str, value: str) -> bool:
    if option in SETTINGS:
        return bool(_SETTING.fullmatch(value))
    if option in REPOSITORIES:
        return bool(_REPOSITORY.fullmatch(value))
    if option in TENSORS:
        return all(_TENSOR.fullmatch(part) for part in re.split(r"(?<=\w),", value))
    return option in TEMPLATE and _is_template_setting(value)


def shown_backend_flags(flags: List[Any]) -> List[Any]:
    option = ""

    def shown(word: str) -> str:
        nonlocal option
        name, equals, value = word.partition("=")
        known = name.replace("_", "-")  # vLLM takes `--max_tokens` too
        is_option = known in OPTIONS
        if is_option:
            option = known
            if not equals:
                return word
        else:
            name, value = "", word
        harmless = _is_harmless(option, value)
        # What follows something private can belong to it, until the next known option. A repository's option takes one
        # value, and a folder and file after that value would look like another repository.
        if not harmless or option in REPOSITORIES:
            option = ""
        if harmless:
            return word
        return name + "=" + WITHHELD if is_option else WITHHELD

    result = []
    for flag in flags:
        text = str(flag)
        # One entry can hold several options. An entry that does not begin with an option is a value as a whole.
        new = " ".join(map(shown, text.split())) if text.startswith("-") else shown(text)
        result.append(flag if new == text else re.sub(r"(\[redacted\])(?: \[redacted\])+", r"\1", new))
    return result
