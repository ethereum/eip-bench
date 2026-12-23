#!/usr/bin/env bash
# The NuGet packages a Nethermind build may use with no network, in the global packages folder $NUGET_PACKAGES
# (/opt/nuget). The one list of both images, which both run this script: the agent sandbox (Dockerfile.agent) and the
# scoring image (Dockerfile), so a package an agent can build against in its sandbox is in every offline scoring build
# too (nethtest, the candidate node). The scoring image's tag hashes this file (clients.nethermind.SCORE_IMAGE): a changed
# set names a new scoring image, which a host must build (sandbox/nethermind/build.sh) before it scores Nethermind.
#   offline-nuget.sh restore <tree>   with network: every solution of the tree, then EXTRA_PACKAGES
#   offline-nuget.sh check <tree>     with no network: every solution of the tree restores, and a scratch project outside
#                                     the tree, whose only package source is $NUGET_PACKAGES, builds and runs against
#                                     EXTRA_PACKAGES
set -euo pipefail

# What the other clients' agents already have offline (BLAKE3: geth's module cache has zeebo/blake3, Reth's registry the
# blake3 crate), and one of the client's own packages.
EXTRA_PACKAGES="Blake3:3.0.2 BouncyCastle.Cryptography:2.7.0"
# What the check runs against them: Blake3 loads its native library for this platform.
SMOKE='System.Console.WriteLine(Blake3.Hasher.Hash(new byte[] { 1 }));'

mode="${1:-}"
tree="${2:-}"
[ -n "$mode" ] && [ -d "$tree/src/Nethermind" ] || { echo "usage: $0 restore|check <nethermind tree>" >&2; exit 2; }
: "${NUGET_PACKAGES:?NUGET_PACKAGES must name the global packages folder}"

# A console project in a new temp dir that references EXTRA_PACKAGES; prints the dir.
scratch() {
  local d p
  d="$(mktemp -d)"
  {
    printf '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
    printf '<TargetFramework>net10.0</TargetFramework></PropertyGroup><ItemGroup>'
    for p in $EXTRA_PACKAGES; do printf '<PackageReference Include="%s" Version="%s" />' "${p%%:*}" "${p#*:}"; done
    printf '</ItemGroup></Project>\n'
  } > "$d/scratch.csproj"
  echo "$d"
}

case "$mode" in
  restore)
    for s in "$tree"/src/Nethermind/*.slnx; do
      echo "restore $s"
      dotnet restore "$s"
    done
    d="$(scratch)"
    dotnet restore "$d/scratch.csproj"
    rm -rf "$d"
    du -sh "$NUGET_PACKAGES"
    ;;
  check)
    log="$(mktemp)"
    for s in "$tree"/src/Nethermind/*.slnx; do
      dotnet restore "$s" > "$log" 2>&1 || { tail -40 "$log"; exit 1; }
    done
    d="$(scratch)"
    printf '%s\n' '<?xml version="1.0" encoding="utf-8"?>' '<configuration>' '  <packageSources>' '    <clear />' \
      "    <add key=\"eipbench-offline\" value=\"$NUGET_PACKAGES\" />" '  </packageSources>' '</configuration>' \
      > "$d/NuGet.Config"
    printf '%s\n' "$SMOKE" > "$d/Program.cs"
    dotnet run --project "$d/scratch.csproj" > "$log" 2>&1 || { tail -40 "$log"; exit 1; }
    echo "offline package set ok: $(tail -1 "$log")"
    rm -rf "$d" "$log"
    ;;
  *)
    echo "usage: $0 restore|check <nethermind tree>" >&2
    exit 2
    ;;
esac
