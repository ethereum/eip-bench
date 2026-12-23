# syntax=docker/dockerfile:1
# Nethermind scoring image eipbench/nethermind:<pin12>-<recipe12> (sandbox/nethermind/build.sh; clients.nethermind
# SCORE_IMAGE hashes the generic base, this file and offline-nuget.sh). The tree at /work/nethermind is the
# client's generic base: upstream NethermindEth/nethermind at the registry pin + patches/nethermind/{benchfork,
# nethtest-strict}.patch (eip_bench.clients.base_tree, its `.exported` id in /opt/BASE_EXPORTED). Network is needed only
# for the NuGet restore below; everything after it runs offline, and the gate / direct / candidate builds run with no
# network at all (eip_bench.clients.nethermind).
#
# What is baked in, so a scoring build is incremental and offline:
#   /opt/nuget            the NuGet global packages folder: offline-nuget.sh's offline package set (every solution of the
#                         tree and its extra packages), the same set as the agent image's
#   artifacts/            Release build of Nethermind.Runner and Nethermind.Test.Runner
FROM mcr.microsoft.com/dotnet/sdk:10.0.300-resolute@sha256:8b3c86c1a43c4d084c20be348dfa8821508003cf5caf02146d30de76256d1dab

RUN apt-get update \
 && apt-get install -y --no-install-recommends git rsync jq python3 \
 && rm -rf /var/lib/apt/lists/*

# NuGetAudit: advisories published after the pin turn the pinned dependency set into build errors (warnings as errors);
# MSBuild reads environment variables as properties, so every build in this image (and every derived one) has it off.
ENV NUGET_PACKAGES=/opt/nuget \
    NuGetAudit=false \
    DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1 \
    DOTNET_CLI_UI_LANGUAGE=en DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE=1 MSBUILDTERMINALLOGGER=off \
    GIT_AUTHOR_NAME=bench GIT_AUTHOR_EMAIL=bench@example.invalid \
    GIT_COMMITTER_NAME=bench GIT_COMMITTER_EMAIL=bench@example.invalid

COPY --from=nethermind src /work/nethermind
COPY --from=nethermind BASE_EXPORTED /opt/BASE_EXPORTED
WORKDIR /work/nethermind
RUN git init -q -b base . && git add -A && git commit -q -m baseline

# The only networked step: the offline package set into /opt/nuget. offline-nuget.sh is the one list of this image and
# the agent image (Dockerfile.agent runs it too), so a package an agent builds against in its sandbox is in every
# offline scoring build here (nethtest, the candidate node). Then the same set with no network.
COPY --chmod=755 offline-nuget.sh /opt/eipbench/offline-nuget.sh
RUN /opt/eipbench/offline-nuget.sh restore /work/nethermind
RUN --network=none /opt/eipbench/offline-nuget.sh check /work/nethermind

# Pre-build Runner + Test.Runner in Release so candidate direct/Hive/devnet builds are incremental and offline.
RUN --network=none cd /work/nethermind \
 && (dotnet build src/Nethermind/Nethermind.Runner -c Release > /tmp/build.log 2>&1 || { tail -60 /tmp/build.log; exit 1; }) \
 && (dotnet build src/Nethermind/Nethermind.Test.Runner -c Release >> /tmp/build.log 2>&1 || { tail -60 /tmp/build.log; exit 1; }) \
 && tail -4 /tmp/build.log && rm /tmp/build.log

CMD ["sleep", "infinity"]
