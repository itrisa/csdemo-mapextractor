#!/usr/bin/env bash
# Installs the Source2Viewer CLI the cs2effects bake uses. The CLI built by build_source2viewer_cs2.sh predates
# 21.2 and can't decode the smoke noise (a BC5 volume texture); 21.2 exports it as one PNG per z slice.
set -euo pipefail

readonly VERSION="21.2"
readonly SHA256="e097d2d69854fa28d2ae7bd3698de23fc922f64a89037abedb3ed8b34527f8ba"
readonly URL="https://github.com/ValveResourceFormat/ValveResourceFormat/releases/download/${VERSION}/cli-linux-x64.zip"
readonly ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly TOOLS_DIR="${ROOT}/tools/source2viewer-effects"
readonly ARCHIVE="${TOOLS_DIR}/cli-linux-x64.zip"

rm -rf "${TOOLS_DIR}"
mkdir -p "${TOOLS_DIR}"
curl --fail --location --retry 3 --output "${ARCHIVE}" "${URL}"
echo "${SHA256}  ${ARCHIVE}" | sha256sum --check -
unzip -oq "${ARCHIVE}" -d "${TOOLS_DIR}"
rm "${ARCHIVE}"
chmod +x "${TOOLS_DIR}/Source2Viewer-CLI"
"${TOOLS_DIR}/Source2Viewer-CLI" --version
