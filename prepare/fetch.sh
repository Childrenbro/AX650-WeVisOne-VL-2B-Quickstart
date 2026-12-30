set -eu
checkout() {
    if [ ! -d "$2/.git" ]; then
        git clone --filter=blob:none --no-checkout "$1" "$2"
    fi
    git -C "$2" checkout --detach "$3"
}
checkout https://github.com/Tencent/WeVisOne-VL.git external/WeVisOne-VL 80ecbdddb9526727c312f2c837d97e0ddf04e01f
checkout https://github.com/AXERA-TECH/Qwen3-VL.AXERA.git external/Qwen3-VL.AXERA a7c0ba324b5eb1bfb4bd89e73370d5553a08fa3e
hf download tencent/WeVisOne-VL-2B --revision fcf8c8ca7fa481b514005ef591c8b72bed39618a --local-dir weights
mkdir -p device/third_party
curl -fLsS --retry 3 https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp -o device/third_party/json.hpp
curl -fLsS --retry 3 https://raw.githubusercontent.com/nlohmann/json/v3.11.3/LICENSE.MIT -o device/third_party/nlohmann_LICENSE.MIT
curl -fLsS --retry 3 https://raw.githubusercontent.com/huggingface/tokenizers/v0.22.2/LICENSE -o device/third_party/HF_tokenizers_LICENSE


