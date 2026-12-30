set -eu
rustup toolchain install 1.90.0 --profile minimal
rustup target add --toolchain 1.90.0 aarch64-unknown-linux-gnu
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc
export AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar
export RUSTFLAGS="--remap-path-prefix=$PWD=. --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo --remap-path-prefix=$HOME=home"
cargo +1.90.0 build --manifest-path device/tokenizer_bridge/Cargo.toml --locked --release --target aarch64-unknown-linux-gnu --target-dir work/rust
mkdir -p device/lib
cp work/rust/aarch64-unknown-linux-gnu/release/libwevisone_hf_tokenizer.so device/lib/

