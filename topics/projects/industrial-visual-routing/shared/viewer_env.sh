# Isolated local checker. No browser network requests or external uploads.
export PLAYWRIGHT_BROWSERS_PATH="$R/browsers" HOME="$R/browser-home" XDG_CACHE_HOME="$R/browser-home/cache"
export CHROMIUM_CHECK="$R/viewer/bin/python"
export CUDA_VISIBLE_DEVICES=""
