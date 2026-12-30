set -eu
g++ -std=c++17 -O3 -ffp-contract=off wevisone_runtime_local.cpp \
  -o wevisone_runtime -L./lib -lwevisone_hf_tokenizer \
  -Wl,-rpath,'$ORIGIN/lib' -lax_engine -lax_sys -ljpeg -lcrypto -pthread
