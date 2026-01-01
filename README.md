Works on my machine. Specifically, only on my machine.

# womm

womm is a tuned build of [larp](https://github.com/larpcity/larp) (LarpCity), the Xbox Series to PC translation layer, for running the title on Linux under Proton. It was tuned and measured on one PC, at one set of settings, at 2560x1440, and nowhere else. 4K was only run in the benchmark below. If your PC is not that PC, womm might be faster for you, slower, or might not start. Nobody knows. That is the name.

The one machine:

| part | exactly this |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 16 GB |
| driver | NVIDIA 620-series |
| CPU | AMD Ryzen 7 7800X3D |
| Linux | Arch Linux |
| Proton | GE-Proton11-16 (its built-in vkd3d-proton) |
| settings | 2560x1440, DLSS (default mode), ray tracing on, Series X profile; measured with 4x frame generation, ships with larp's 2x default |

## Example

On that machine, plain public LarpCity v1.3.1 for Linux (unmodified) against womm, two scripted in-game runs each, taken in turn (public, womm, public, womm):

```
                              larp v1.3.1    womm
average real fps              41.3           51.5     (+10.2 fps)
at matched draw counts                                +25.6 %  (bands +21 to +31 %)
lowest 5-second average       33.4           40.5
99th percentile frame time    28.1 ms        22.4 ms
run-to-run spread             9 %            0.4 %
```

How it was measured: each run was about 9 minutes from the same restored save, with the same scripted input (running and jumping through the open world) and the settings above. Real (not generated) frames per second were compared in bands of matched draw counts. The base is the public larp v1.3.1 Linux release, unmodified, with its own launch settings. Two runs each is still not a study. Treat the number as "clearly faster here", not as a promise anywhere else.

The same route at PortWatch Lab's test settings (3840x2160 output, DLSS Quality, no frame generation, ray tracing on), two runs each:

```
                              larp v1.3.1    womm
average real fps              29.1           37.5     (+8.4 fps)
at matched draw counts                                +30.4 %
99th percentile frame time    38.2 ms        30.8 ms
```

## Features

Everything is in `larp.exe` and the replacement shader folder. Each change has its own environment switch (`=0` turns it off), so you can go back to upstream behaviour one piece at a time.

- **Speed-ups that keep the picture the same.** The title's fence waits park instead of spinning. Command lists are translated off the title's thread. The fed descriptor heap is written straight into GPU upload memory. The title's async compute runs on a real compute queue. Static table constants bind as root views. Mesh programs run in passes. The build is fat LTO with one codegen unit. Two hot compute shaders (MatMul and a volumetrics pass) have faster replacements that a bench showed to be bit-exact.
- **Fewer stutters.** Mip uploads are sent in time slices, and no longer make or drag in textures nobody can see yet, so cutscenes hitch less. Texture uploads on the graphics queue wait for compute work only when that work can touch them. Deferred lists follow the Reflex sleep.
- **Crash guards.** Pool and use-after-free guards on view-heap slots, a texture grace period, view age holds, kind checks on every texture and typed-buffer pick, and a safety timeout on fence waits.
- **Corrected replacement shaders.** About 55 of larp's replacement shaders read integer textures through float views, or lost non-uniform handle marks. womm's copies read them as integers and keep the marks.
- **Frame generation pacing.** At 4x, each generated frame gets its own deadline, and the pictures have their own queue.

## Install (one command)

Unpack the womm zip anywhere, open a terminal in its folder and run:

```
./install-womm.sh
```

Run it as your normal user, not as root. It:

1. checks that `curl`, `unzip`, `sha256sum`, `python3`, `umu-run` and `winetricks` are there, and tells you which are missing. It asks before going on if it finds no NVIDIA GPU or a card other than an RTX 5080.
2. downloads `larp-v1.3.1-linux-rc.3-linux-FULL.zip` from larp's GitHub release, checks its SHA-256 against larp's published one, and unpacks it into `~/Games/womm` (choose another folder with `--dir`). Then it puts womm's `larp.exe`, shader folder and `womm-play.sh` on top. larp's own `larp.exe` is kept as `Larp/bin/larp.exe.larp-orig`.
3. finds Proton the way larp's own scripts do (`PROTONPATH` wins). You need Proton Experimental or GE-Proton11-16 or newer.
4. runs larp's `linux/setup.sh` (Proton prefix and `d3dcompiler_47`).
5. asks once for the game's executable (or pass `--game /path/to/the-game-executable.exe`) and remembers it in `~/.config/womm/game`.
6. adds "womm" to your application menu (skip it with `--no-desktop`).

Running it again updates womm in place. It never touches your saves, settings or caches in `~/.local/share/larp` and `~/.cache/larp`.

To remove womm (install folder, menu entry and `~/.config/womm`; saves and caches stay):

```
./install-womm.sh --uninstall
```

The first start compiles shaders for a long time (20-60 minutes) on a black or landing screen. Let it finish once; later starts are fast. The log is `~/.local/share/larp/play.log`.

## Install (manual)

If you would rather not use the installer: you need the upstream larp package womm was built on, and the title itself. womm includes neither.

1. Download `larp-v1.3.1-linux-rc.3-linux-FULL.zip` from larp's [v1.3.1-linux-rc.3 release](https://github.com/larpcity/larp/releases/tag/v1.3.1-linux-rc.3) and extract it. You get a `Larp` folder.
2. Set it up as larp's `README-LINUX.txt` says (`cd Larp/linux && ./setup.sh`). Check that it runs before you add womm.
3. Extract the womm zip into the folder that contains `Larp`, so its `Larp/` lands on top of larp's (`install-womm.sh` and the other top-level files can go anywhere). It replaces `Larp/bin/larp.exe` and adds to `Larp/bin/shader-replace/`. Keep a copy of larp's `larp.exe` if you want to go back.

The first start rebuilds the shader cache, because the translation changed. Expect a long wait on the landing screen (up to about 25 minutes on the machine above, longer on slower CPUs). Later starts are fast.

## Use

```
cd Larp
./womm-play.sh /path/to/the-game-executable.exe
```

Give it the path to the game's executable, as you would give it to larp's `run.sh`. `womm-play.sh` runs larp's own `linux/run.sh` with the settings womm was measured with:

- `VKD3D_CONFIG=pipeline_library_app_cache,no_descriptor_heap`
- `LARP_TEXSEND_COPY=0` (texture uploads stay on the graphics queue)
- `LARP_FOG_FIX_5522=0` (the older fog fix port stays off)

Anything you export yourself wins. For example, to turn the upload narrowing off for one run:

```
LARP_UPLOAD_WAIT_NARROW=0 ./womm-play.sh /path/to/the-game-executable.exe
```

Frame generation stays at larp's default of 2x (larp's `run.sh` sets it). For 4x, export `LARP_FRAME_GENERATION=4x`. Note that larp's `run.sh` also defaults DLSS to Balanced unless you set `LARP_UPSCALER_SCALE` or pick a mode in the F10 menu.

## Verify it

The accounts behind womm are throwaways. That looks shady, so do not take this README's word for anything: check it yourself, or have an AI agent do it, before you run it.

**What womm changed.** The first commit of this repository is the whole source `larp.exe` was built from (the release zip's `source/larp-womm-rc2-src.tar.gz` is the same tree). The second adds the release's other files in `release/`: the installer, the launcher, the replacement shader sources and the zip's `SHA256SUMS`. To see every line womm changed against larp's own v1.3.1-linux-rc.3:

```
git clone https://github.com/larpcity/larp && cd larp
git fetch https://github.com/womm-six/womm main:womm
git diff v1.3.1-linux-rc.3 womm --stat
git diff v1.3.1-linux-rc.3 womm
```

That diff is everything there is to review. Most of it is in `crates/larp-gpu` and `crates/larp-shader`. womm's replacement shaders are in `shaders/` and their sources in `release/shader-src/`.

**What the installer does.** `install-womm.sh` (`release/install-womm.sh` here) is about 200 lines of bash. It only downloads larp's own release zip from larp's GitHub and refuses it unless the SHA-256 matches. It checks womm's files against `SHA256SUMS` before it copies anything. It needs no root.

**The exe.** `tools/womm/build.sh` builds `larp.exe` from this source the way the release was built: fixed paths, fixed build date, no clock time. Then compare yours with the release's:

```
tools/womm/compare-exe.py target-womm/x86_64-pc-windows-msvc/release/larp.exe /path/to/release/Larp/bin/larp.exe
```

It ignores only the link stamp and the debug-file id (20 bytes), which come from a hash of the debug symbols, and those record the folder you built in. Everything else must match byte for byte. Two builds on the release machine, in different folders, matched. Yours matches only with the same tool versions, listed in `release/WOMM-BUILD.txt`. The exe also holds shaders compiled by dxc, and dxc versions differ between distros. If your hash differs, the source diff above is the check that counts.

## Notes

- **It is tuned for one machine, at 1440p.** Other NVIDIA cards may work. AMD and Intel cards, Windows, other Proton versions and other drivers were never tried. Neither were other resolutions or profiles, and 4K only got the benchmark runs above.
- It is a test build. Its code line has had some hours of play and a few scripted runs on that machine, and no long soaks. If it crashes, go back to larp's own `larp.exe`.
- Logs land where larp puts them (`~/.local/share/larp/play.log`). Read a log before you share it: it can contain your user name.
- Please do not report womm problems to larp. They did not make womm, and they should not have to support it.

### What came from where

womm is larp v1.3.1-linux-rc.3 plus local changes. Many are ports of upstream larp pull requests, by number:

- Crash and correctness fixes: #595, #2187, #2404, #2410, #4021, #5145, #5655.
- Translator: #3758, #3883, the #5460 series (#5478), #5458 (build flags part, #5476).
- Replacement shaders: #5457 (#5475).
- Speed: #3458, #3863, #4477 with #5602, #5510, #5507, #6204.
- Off by default, switch on to try: #3600 (native FP16), #5522 (fog), fb20aea (short f16 narrowing).

The rest (upload narrowing, mip slicing, pacing, queue and memory placement work, shader corrections) was written for womm. larp is itself a community fork of CNF's original build. All credit for that build goes to CNF, and for larp to the larp developers and contributors. All the blame for womm stays here.

## License

GPL-3.0-or-later, the same as larp. See `LICENSE` (`LICENSE.txt` in the zip). The complete source of this build is this repository, and in the zip's `source/` folder: `larp-womm-rc2-src.tar.gz` (the whole tree `larp.exe` was built from) and `shader-src/` (womm's replacement shader sources). `THIRD-PARTY-NOTICES.txt` lists the code from others that is built into `larp.exe`.

womm ships no NVIDIA, AMD or Microsoft runtime files and no files from the title. DLSS, FSR, the D3D12 Agility runtime and the Visual C++ runtime come from larp's own package. `d3dcompiler_47.dll` is installed by larp's `setup.sh`.
