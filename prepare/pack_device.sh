set -eu
dest=work/board
mkdir -p "$dest"/{assets,lib,third_party}
cp device/{build.sh,wevisone_runtime_local.cpp,ax_buffers.hpp,local_frontend.hpp,run_image.py,livingroom.jpg} "$dest/"
cp device/config.example.json "$dest/config.json"
cp device/assets/{runtime_config.json,model_manifest.tsv,embeddings.bf16.bin,vocab.bin,tokenizer.json} "$dest/assets/"
cp device/lib/libwevisone_hf_tokenizer.so "$dest/lib/"
cp device/third_party/{json.hpp,HF_tokenizers_LICENSE,nlohmann_LICENSE.MIT} "$dest/third_party/"

