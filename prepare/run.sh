set -eu
export PYTHONPATH="external/WeVisOne-VL${PYTHONPATH:+:$PYTHONPATH}"
case "$1" in
    vision)
        if [ ! -s vision/wevisone_vision_640.onnx ]; then python prepare/export_vision.py; fi
        if [ ! -s vision/wevisone_vision_640_ax650_v2.onnx ]; then python vision/patch_vision_ax650_v2.py; fi
        if [ ! -f vision/split4/manifest.json ]; then python vision/split_vision640.py; fi
        for n in 0 1 2 3; do cp "vision/split4/vision_$n.onnx" vision/; done
        python prepare/calibrate.py vision ;;
    pixel)
        python prepare/objects.py
        python prepare/export_pixel.py
        python prepare/split_pixel.py
        python prepare/calibrate.py pixel ;;
    device)
        python prepare/assets.py
        bash prepare/arm64.sh ;;
    *) echo "Usage: bash prepare/run.sh vision|pixel|device"; exit 2 ;;
esac

