#!/bin/bash
# Use inside a private workspace, the caller supplies IA. Keep signed redirects out of logs.
set -eu
umask 077
download() {
  local dir="$IA/$1/$2" file="$3" url="$4"
  mkdir -p "$dir"
  (
  flock -n 9 || exit 1
  cd "$dir"
  echo "$(date -u -Is) $url"
  if [ ! -f "$file" ]; then
    curl --connect-timeout 18 --speed-time 70 --speed-limit 1024 --fail -LSs --retry 5 --retry-delay 8 --continue-at - --output "$file.part" --write-out "%{http_code} %{size_download} %{speed_download}\n" "$url" && mv "$file.part" "$file"
  fi
  test -f "$file" && sha256sum "$file" && date -u -Is
  ) 9>"$dir/$file.lck" >>"$dir/$file.log" 2>&1
}
download TRODO 1 trodo-v01.zip https://data.mendeley.com/datasets/6y8m379mkt/1/files/563bd4b1-26a5-42a4-ac7d-c7bf8573bccd/trodo-v01.zip &
download KSDD2 20230928 KolektorSDD2.zip https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip &
download VisA 20220922 VisA_20220922.tar https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar &
download MVTec 2019 mvtec_anomaly_detection.tar.xz https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz &
download TRODO 1 manifest.json 'https://data.mendeley.com/public-api/datasets/6y8m379mkt/files?folder_id=root&version=1' &
download VisA 20220922 1cls.csv https://raw.githubusercontent.com/amazon-science/spot-diff/2a692ab575001cbde74d402d897a7286086c6199/split_csv/1cls.csv &
wait
