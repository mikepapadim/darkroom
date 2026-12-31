# Darkroom: CPU and GPU inference in one JVM

[![build](https://github.com/mikepapadim/darkroom/actions/workflows/build.yml/badge.svg)](https://github.com/mikepapadim/darkroom/actions/workflows/build.yml)

Describe a photograph, and watch it develop: rough and red after a few seconds, sharp and in colour at the end. 1024 x 1024 pixels, painted by Java
on your own GPU.

```bash
jbang darkroom@mikepapadim
```

On Linux or Windows with an NVIDIA GPU of 8 GB, or on a Mac with an Apple chip; [what else it needs](#run-it).

![The whole page: the prompt is typed, and a purple tornado with a golden honeycomb rises from a cup of coffee in red darkroom light. It is enlarged 4 times, until a bee with a drop of honey is sharp. Then it is made 3D and turned around with the mouse. Beside it, the page shows which library works, and live numbers from Quarkus](media/tornado-3d.gif)

[The video](media/tornado-3d.mp4) is slower and larger. On an RTX 4090 that had already made one picture, this one was painted in 3.2 s, [enlarged](#enlarge-it) to 4096 x 4096 in 10.8 s, and
[made 3D](#make-it-3d) in 19.2 s. Long waits are sped up, and say by how much. The 3D tornado is made from the picture of 1024 x 1024, not from the enlarged one.
Older ones: [the same words](media/java-tornado.mp4) with four drafts, a large print and a change by a sentence, on an RTX 3070; and
[a library in a tree and an old fisherman](media/darkroom.mp4), on the first version of the page.

Four neural networks make a picture in one Java process: three on the GPU, and one on the CPU. No Python, no cloud:

- **[jitNN](https://github.com/beestream-ai/jitNN)** runs the three networks of FLUX.2 klein 4B: one reads your words, one paints, one develops the pixels.
- **[TornadoVM](https://github.com/beehive-lab/TornadoVM)** compiles the Java kernels under it for the GPU, to CUDA or to Metal, and calls cuBLAS on NVIDIA.
- **[jinfer](https://github.com/qxoticai/qxotic)** runs a language model on the CPU, which turns a short idea into a description.
- **[Quarkus](https://quarkus.io)** puts it on a page, with a live monitor of the GPU, the CPU and Java.

![A library in a tree, a whale of glass, an old fisherman, and a fox in the rain](media/four.jpg)

These four are from Darkroom too.

## Four drafts, one print

Choose "4 drafts" and Java paints four small pictures on one sheet. Pick the best and press "Print it large": the painter makes it again at 1024 x 1024 with the
draft as its guide, so the picture stays the one you chose and gains detail.

![Four drafts of a fox develop on one sheet; one is chosen and printed large, and a line is dragged between the draft and the print](media/drafts.gif)

Four drafts of 512 x 512 took 23.7 to 24.0 s on an RTX 3070, a large print 16.3 to 16.9 s ([the video](media/drafts.mp4), painting at 4 times the speed).

## Make it 3D

Press "Make it 3D" under a finished picture. Its main thing comes off the paper in red light, gets its colours, and you can walk around it.

![A rusty toy robot, an old fisherman in a yellow raincoat and a red convertible: each print glows red, the thing rises from it, gets its colours and turns around once](media/object.gif)

These three are from pictures made with Darkroom, filmed with "Save film" ([the video](media/object.mp4)). Here are four things from other sides, beside the pictures they came from:

![Four pictures, a robot, a fisherman, a teapot shaped like an elephant and a fox, and each thing seen from four sides](media/object.jpg)

The back is invented, since the picture does not show it: it is likely, not true. It works best with one animal, person, plant or object that is wholly in the picture. Darkroom sculpts
one thing and not a whole scene. "Save film" makes a clip of 12 s in your browser, which says that it is AI-generated. "Save" gives the thing as a file of
262,144 Gaussian splats (`.splat`), which other viewers read too. The page draws them with WebGL 2 and no library.

The fox shows the limits: its back has colours that no fox has. "Sculpt again" tries with other chances, and gives another back.

| From a picture of 1024 x 1024, on an RTX 4090 | |
|---|---:|
| The first thing, and the next ones | 24 to 25 s, 17.6 to 18.1 s |
| Of a next one: cut out, look, sculpt, cast | 6.1 + 1.3 + 9.3 + 1.1 s |

This has only been run on an RTX 4090 so far, with Java held to 6 GB of it. It asks for 6.2 GB of free memory, for the painter; the sculptor itself took 2.5 GB. The native image gave the same splats for two things, byte for byte, but took 29 s for
a next one: it was built with Mandrel, where Java's own loops ran slower.

First FLUX.2 klein paints the thing again, alone and on black, so Darkroom needs no extra network to cut it out. Then come the networks of
[TripoSplat](https://github.com/VAST-AI-Research/TripoSplat), from 2026, under the MIT License: Meta's DINOv3 looks at the thing, a network with 24 layers finds its shape in 20 steps,
and a small one makes the splats.

**DINOv3 has a licence of its own**, the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), and Darkroom asks you to agree before it downloads 3 GB of networks, once.
It needs an NVIDIA GPU, so the button is not there on a Mac.

## Enlarge it

Press "Enlarge" under a finished picture for one two or four times as wide and as high, up to 4096 x 4096. [Kandinsky ImageSR 2.0 Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash),
a network of 2 billion numbers from December 2026, does that in one look, without words. "Look closely" shows a large picture pixel by pixel around the pointer, with the line between before and after.

![Six parts of pictures, enlarged plainly on the left and with the network on the right: a face, a painted shop sign, an ink drawing of a ship, an owl at night, the fur of a fox, and moss with leaves](media/enlarge.jpg)

Left: enlarged plainly. Right: with the network. The finer detail is invented: it is likely, not true. Large letters stayed as they were here, with the painter's own
mistakes. Tiny blurred marks, as on the backs of books, became sharp, but still no words.

| On an RTX 3070 | First | Next |
|---|---:|---:|
| 512 to 1024 | 5.7 s | 4.1 to 4.3 s |
| 1024 to 2048 | 13.1 s | 9.2 s |
| 1024 to 4096 | 31.7 s | |

With the PCIe link at generation 1. The native image took 7.5 s for its first one from 512 to 1024, and 5.2 to 5.4 s for the next.

| On an M3 Pro | First | Next |
|---|---:|---:|
| 512 to 1024 | 11.2 s | 9.1 s |
| 1024 to 2048 | 38.0 s | 37.6 s |
| 1024 to 4096 | 156.7 s | |

The first enlargement downloads 2.4 GB. An enlarged picture can be enlarged again up to 16 million pixels, but not changed.

## Wide and tall

Pictures can be square, wide (1344 x 768) or tall (768 x 1344). A wide one took 16.8 s on an RTX 3070, about as long as a square one. Drafts, large prints and
changes keep the shape.

![Wide: a whale of clear glass over a lake at sunrise. Tall: a person with a red umbrella in a rainy street at night](media/shapes.jpg)

## Three painters

Choose who paints: FLUX.2 klein, MOSS-Image or FLUX.3 klein.

[MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) is a network of 5 billion numbers from October 2026.
Its words are read by a language model of 9 billion numbers, Qwen3.5, and that one runs in jinfer on the CPU, so every picture is made by both processors: 0.6 to
0.7 s of reading on the CPU for about 80 words, then the painting on the GPU.

![A fox beside a signpost that reads DARKROOM, a pocket watch, a cafe with a neon sign that reads JAVA and a board that reads FRESH COFFEE, and a whale of glass over a lake](media/moss.jpg)

These four are from MOSS-Image, and not picked from many. It likes long descriptions. On the page, "Change it" and "Print it large" work on its pictures too: all painters think in the
same patches, so FLUX.2 can go on where another one stopped.

[FLUX.3 Image klein](https://huggingface.co/unsloth/flux-3-image-klein-GGUF), from October 2026 too, has 5.6 billion numbers. It follows the words most closely:

![Six pictures by FLUX.2 above, and the same six descriptions by FLUX.3 below: a fisherman, a bakery, hands with a cup, a fox, a glass cube with a pyramid beside a sphere, and a night market](media/flux3.jpg)

Above FLUX.2, below FLUX.3, one try each at 512 x 512. FLUX.2 wrote "BUTER", and put the pyramid on the sphere instead of the cube. The other pictures are a matter of taste;
FLUX.2 has the stronger colours. FLUX.3 takes 8 steps instead of 4. It also does "Change it" when it is chosen, but a marked part, a large print and a film are always painted by FLUX.2.

**FLUX.3 has a licence of its own**, the [FLUX Kommunity License](https://huggingface.co/unsloth/flux-3-image-klein/blob/67662613c10c92a1364cb3da8c6f7447977c7ce9/LICENSE.md), and Darkroom asks you to agree
before it downloads the network. In short: it is free for non-commercial use, and for commercial use if you and your affiliates have less than 5 million US dollars of yearly revenue and filter or review the
pictures. The word list of Darkroom is not enough for that. The licence itself decides, not this summary. FLUX.2 and MOSS-Image are under the Apache License 2.0.

| On an RTX 3070, networks loaded | FLUX.2 klein | MOSS-Image | FLUX.3 klein |
|---|---|---|---|
| 1024 x 1024 | 13.6 s | 18.2 to 20.5 s | 19.8 s |
| Four drafts of 512 x 512 | 23.7 to 24.0 s | 20.0 s | not measured |
| Download | 5.3 GB | 10.1 GB more, when first chosen | 6.2 GB more, when first chosen |

The 13.6 s and the 18.2 s are without the reading, since the words were read before; the 19.8 s, in the native image, are with 1.5 s of reading. When you switch, the other painter leaves the memory, and the next picture takes a few seconds longer.

## Change it

Say what should be different, and Java paints the same picture again with that change. Drag the line to compare before and after. Changes can follow each other.

![A cabin by a lake in summer turns to winter, and then to night, while a line is dragged between before and after](media/change-it.gif)

![The cabin in summer, in winter, and at night with northern lights](media/cabin.jpg)

"Make it deep winter, with snow on the roof and the lake frozen", then "Make it night, with warm light in the windows and green northern lights in the sky". It
does not always do all you ask: here the lake did not freeze. A change of a 1024 x 1024 picture took 30 and 33 s, and 26 s with words it had read before
([the video](media/change-it.mp4), painting at 5 times the speed). It works on pictures made with Darkroom, from this version on; you cannot load your own.

"Stop", or the Esc key, ends a picture after the step it is at: within 0.2 to 3.2 s when it was tried. The networks stay loaded for the next one.

"Close", at the top of the page, ends the program and frees the GPU and the memory. A picture in the making ends after the step it is at first. In the terminal, Ctrl + C does the same;
Ctrl + Z only pauses Darkroom, which then keeps its memory and port 8104.

## Paint a part anew

Press "Mark a part", brush over something, and say what belongs there. Only that part is painted again, and it fits into the light and the lines around it.
Say nothing, and what was there goes away.

![A loaf of bread becomes a sleeping cat, and a blue jug disappears. A red boat appears on a lake, and a balloon above a cabin](media/repaint.jpg)

Left: the pictures before. "A sleeping ginger cat lying on the wooden table" over the bread, and no words over the jug, whose shadow stays, since it was not marked.
Pixels that are not marked stay exactly as they were, but for a soft edge of about 40 pixels. The painter sees the picture with a hole in it, so it knows the
place; after each of its four steps, the rest of the picture is put back. In a picture of 512 x 512 this took 5.9 and 8 s on an RTX 3070.
Of a larger picture, the painter gets a window of 768 x 768 around the part, unless the part is too big for that: in one of 1024 x 1024, this took 11.6 and 15.6 s, the
longer one with the networks still to be loaded.

## A film from one picture to another

Press "Film" under a picture, choose another one of the same size and shape, and Java paints seven pictures on the way from one to the other.

![A cabin by a lake turns into a kitchen: a table with bread appears on the shore, then a room closes around it, with the mountains still in the window](media/film.gif)

This is no cross-fade of two pictures. Both are blended under noise, and their descriptions too, and the painter clears that up into something that could be a
picture of its own. The film starts and ends with the very pictures you chose. "Save film" makes a clip of 6 s in your browser, with a line that says it is
AI-generated. For 512 x 512 it took 19.9 s on an RTX 3070, for two pictures made in an earlier run of the program.

## Every picture remembers

Click an earlier picture to see its words. "Use again" puts back its words, seed and size, and the same three gave the same picture, pixel for pixel, on the
computer it was tried on. A changed picture leads back to the one before it. All of this is in the PNG itself, along with the
[IPTC mark](https://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia) that tells other programs that a trained model made it.

## All your pictures

"All pictures", or the G key, puts them on one table. Search looks in the words of a picture and of those it was made from, and a star keeps your favourites. The
left and right arrow keys go through the pictures, one by one.

![A table of pictures, on a wide screen and on a phone](media/gallery.jpg)

Small copies and the list of favourites are kept beside the pictures, in `small` and `favourites.txt`.

## Describe it for me

Type a few words, press the button, and a language model (Qwen3.5 4B) writes the description while you watch. It runs in jinfer on the CPU, so the GPU stays
free for the painter. You can change its words, or go back to yours.

![Left: a man plays a guitar with a cat on his lap. Right: a ginger cat plays a bouzouki by itself](media/describe.jpg)

"A cat playing bouzouki in a taverna", with the same seed. Left: only these words. Right: the description. It does not always help; a short idea that already
works may only come out different. A description took 5 to 9 s on a Core i9-14900, and its first words appear sooner. Ideas in other languages work too; Greek is the one that was tried.

## Run it

```bash
jbang darkroom@mikepapadim
```

JBang asks once whether you trust this source.

Then open http://localhost:8104. The first start looks whether this computer has what is needed, and downloads 5.3 GB of networks to `~/.cache/darkroom`; the
first description downloads another 2.7 GB. A download goes on where it was when the connection breaks. If port 8104 is taken: `PORT=8105 jbang darkroom@mikepapadim`. TornadoVM comes from Maven Central;
there is no SDK to install. Without JBang: clone this repository and use `./run.sh`, with JDK 25, or one of the [two faster ways to start](#start-faster).

**On Linux** you need x86-64, an NVIDIA GPU with 8 GB, its driver, the CUDA toolkit 12.6 or newer, cuDNN 9 (without it, developing takes about five times longer), and 32 GB of memory: Java held up to 15 GB here. A picture of 1024 x 1024
takes up to 7 GB of the GPU, so close what else uses it; Darkroom waits up to a minute for room. Smaller pictures need less. This has only been run on an RTX 3070 so far.

**On Windows** you need the same as on Linux, with cuDNN 9 for the same version of CUDA as the toolkit; Darkroom finds it where its installer puts it. Without JBang, use `./run.sh` in Git Bash, which comes with Git.
This has only been run on an RTX 4070 Ti so far, on Windows 11.

**On a Mac** you need an Apple chip, and nothing to install besides JBang, or JDK 25 for `./run.sh`. The GPU shares the memory of the computer: Java held 16 to 21 GB of it here.
This has only been run on an M3 Pro with 36 GB so far, on macOS 26.

The page has a monitor with the load, memory and power of the GPU, the load of the CPU, and the memory of Java. Its numbers come from
[Quarkus](https://quarkus.io/guides/telemetry-micrometer) at `/q/metrics`, in the Prometheus format, with the time of each step as `darkroom_step_seconds`.
It also shows how long one step of painting takes, the energy the GPU took for a picture, how many plans jitNN compiled from Java for the GPU, how many kernels ran, and how fast Darkroom started.
The GPU's numbers count all programs; Java reads them from NVIDIA's library, which comes with the driver, or asks macOS, which does not tell the heat and the power.

`PORT` changes the port, `GPU_MEMORY` (6GB) how much of the GPU Java may use, and `DARKROOM_FOLDER` where the networks are.
The server listens on localhost only. Pictures are saved in `~/Pictures/darkroom/made`, with their patches in a folder beside them (2 MB each), for later changes.

## Start faster

Nothing here needs a special JVM, so Darkroom also runs with a [Project Leyden](https://openjdk.org/projects/leyden/) cache, and as a native image of
[GraalVM](https://www.graalvm.org): one program that contains the page, the language model's engine, TornadoVM and its compiler, and still compiles the Java
kernels for your GPU when it runs.

| | Page answers after | Memory before the first picture | On the disk |
|---|---:|---:|---:|
| `./run.sh` | 0.57 s | 0.4 GB | JDK and jars |
| `./run.sh leyden` | 0.38 s | 0.4 GB | the same, and a cache of 51 MB |
| `./run.sh native` | 0.04 s | 0.2 GB | 95 MB, no JDK |

Medians of three starts on a Core i9-14900, with the networks already downloaded. **Only the start gets faster.** A picture took as long in every one: run in turn, the first two
pictures took 22.4 and 19.0 s native, and 22.6 and 19.0 s on the JVM. That time goes to the GPU and to copying the networks there. With the same words and seed, the native image painted the same pixels as the JVM, in all
shapes, drafts, a change and a large print.

- `./run.sh leyden` starts Darkroom once more after a build, to learn what it loads. It needs JDK 25 or newer, and learns again when the JDK changes. It does not work on Windows so far.
- `./run.sh native` works on Linux only so far. It needs GraalVM 25.0.4 or newer in `GRAALVM_HOME`, gcc, and about 5 GB of memory for a build of a minute on 24 cores. To take the program elsewhere, copy
  `target/darkroom-0.2.0-runner` with the `.so` files beside it. The driver, the CUDA toolkit and cuDNN are still needed there.

## Try

1. **Say what, where, which light, which lens.** "An old lighthouse in a storm at night, long exposure photograph" works better than "lighthouse".
2. **Change a few words and keep the seed**, for a variation of the same picture.
3. **Ask for a sign with one short word on it.** Small text in the background often comes out as nonsense, and hands can still go wrong.

## How it works

A picture is a grid of patches of 16 x 16 pixels, with 128 numbers each. It starts as noise. There is [a drawing](#who-works-when-and-where) of all this below.

1. [`PromptReader`](src/main/java/darkroom/PromptReader.java) reads the prompt with Qwen3 4B. It does not want an answer: it takes what the network has in
   mind after layers 9, 18 and 27.
2. [`Painter`](src/main/java/darkroom/Painter.java) is the transformer, with 25 layers. It looks at the noise and the words, and says where the
   clean picture lies. Four such steps are enough.
   For a change, it also sees the patches of the earlier picture, marked as from another time.
   [`Flux3Painter`](src/main/java/darkroom/Flux3Painter.java) does the same with FLUX.3: words and picture have five layers each for themselves and 28 in common, and it is also told how
   noisy the picture will be after the step. [`Artist`](src/main/java/darkroom/Artist.java) knows all painters and their readers.
3. [`Preview`](src/main/java/darkroom/Preview.java) turns the patches into rough colours with one small matrix, for the red picture on the page.
4. [`Developer`](src/main/java/darkroom/Developer.java) is the decoder, which makes the pixels. Its picture never
   leaves the GPU: [`Kernels`](src/main/java/darkroom/Kernels.java) has the group norm, written in Java with `KernelContext`, and cuDNN does the
   convolutions in 16 bits, a few rows at a time, since cuDNN needs much memory of its own. The norm looks at the whole picture, so there are no seams.

The three do not fit into 8 GB together, so they take turns.

[`Enlargement`](src/main/java/darkroom/Enlargement.java) works on pixels instead: it enlarges the picture plainly, [`Scanner`](src/main/java/darkroom/Scanner.java) turns it into points of 8 x 8 pixels,
[`Enlarger`](src/main/java/darkroom/Enlarger.java) sharpens them in one look with 47 layers, and `Developer` makes pixels again, in tiles that fade into each other. The colours are then taken from the plain
enlargement, as the publishers do. Each place of the enlarger looks only at the 31 x 31 around it, on the GPU's tensor cores ([`Nearby`](src/main/java/darkroom/Nearby.java)), and all layers share
four tables, so that 4096 x 4096 pixels fit into 5.4 GB.

A thing in 3D takes five classes. [`Cutout`](src/main/java/darkroom/Cutout.java) takes the thing, which the painter has painted again on black, and puts it in the middle.
[`Sight`](src/main/java/darkroom/Sight.java) and `Scanner` look at it, [`Sculptor`](src/main/java/darkroom/Sculptor.java) thinks of 8192 rows of 16 numbers, its idea of the thing, and
[`Caster`](src/main/java/darkroom/Caster.java) asks this idea where there is something, in ever smaller cubes, and puts 32 splats at each of 8192 places. In every step, the sculptor's 12,294 rows all look at each other.
[`Together`](src/main/java/darkroom/Together.java) does that on the tensor cores.

On a Mac there is no cuBLAS or cuDNN. There, [`Metal`](src/main/java/darkroom/Metal.java) has the matrix product, attention, the norm and the convolution, in Java too:
TornadoVM turns the 8 x 8 matrices of `KernelContext` into those that Apple's GPUs multiply in one instruction. [`MetalNearby`](src/main/java/darkroom/MetalNearby.java) is the attention of the enlarger there.

## Is it right?

The weights are those of the published model, in 4 bits (GGUF). [`check.sh`](check.sh) compares the Java networks with the
[diffusers](https://github.com/huggingface/diffusers) library, which runs on the CPU with [`check/ref/ref.py`](check/ref/ref.py), for a picture of 256 x 256:

| On an RTX 3070 | Cosine | Relative error |
|---|---:|---:|
| Words, after 27 layers | 1.000000 | 0.00000 |
| Patches, after all four steps | 0.999873 | 0.01596 |
| First step of a change | 0.999994 | 0.00343 |
| First step of a wide picture, from an earlier one of another size | 0.999989 | 0.00474 |
| Pixels of a wide picture | 1.000000 | 0.00043 |
| Pixels | 1.000000 | 0.00041 |

The painter multiplies in BF16, the type the model was published in, and the library in FP32. With `-Dproducts=F32`, the patches are at 0.999982 and 0.00599.

| On an M3 Pro | Cosine | Relative error |
|---|---:|---:|
| Words, after 27 layers | 1.000000 | 0.00012 |
| Patches, after all four steps | 0.999992 | 0.00397 |
| First step of a change | 0.999999 | 0.00124 |
| First step of a wide picture, from an earlier one of another size | 0.999998 | 0.00212 |
| Pixels of a wide picture | 1.000000 | 0.00035 |
| Pixels | 1.000000 | 0.00033 |
| FLUX.3: words, after 32 layers | 1.000000 | 0.00027 |
| FLUX.3: first step | 0.999998 | 0.00212 |
| FLUX.3: patches, after four steps | 0.999965 | 0.00840 |
| FLUX.3: first step of a change | 0.999999 | 0.00117 |
| Enlarger: points, from the scanner | 0.999566 | 0.02946 |
| Enlarger: points, from those of the reference | 1.000000 | 0.00013 |
| Enlarger: pixels, from the points of the reference | 1.000000 | 0.00018 |
| Enlarger: the whole way | 0.999989 | 0.00459 |

MOSS-Image is compared with its publishers' own pipeline and the transformers library in [`check/ref/moss.py`](check/ref/moss.py), with the same 4-bit weights:

| On an RTX 3070 | Cosine | Relative error |
|---|---:|---:|
| Words, from jinfer on the CPU | 0.998134 | 0.06107 |
| First step | 0.999651 | 0.02641 |
| Patches, after all four steps | 0.990394 | 0.13861 |
| Patches, after all four steps, with `-Dproducts=F32` | 0.998766 | 0.04968 |

The steps start from the words of the reference. The difference is larger than for FLUX.2: BF16 rounds more here, in a network of 42 layers.

The enlarger is compared with its publishers' own code in [`check/ref/enlarge.py`](check/ref/enlarge.py), from 256 x 384 to 512 x 768, with the same 8-bit weights:

| On an RTX 3070 | Cosine | Relative error |
|---|---:|---:|
| Points, from the scanner | 0.999709 | 0.02411 |
| Points, after the enlarger, from those of the reference | 1.000000 | 0.00026 |
| Pixels, from the points of the reference | 1.000000 | 0.00040 |
| The whole way, from picture to picture | 0.999974 | 0.00716 |

The scanner is sensitive: a change of its picture by 0.0001 moves the reference's own points by 0.022.

The networks for a thing in 3D are compared with their publishers' code in [`check/ref/object.py`](check/ref/object.py), which runs with PyTorch on the same GPU and with the same 16-bit weights:

| On an RTX 4090 | Cosine | Relative error |
|---|---:|---:|
| What DINOv3 sees | 1.000000 | 0.00087 |
| Patches, from the scanner | 1.000000 | 0.00096 |
| First step of the sculptor | 0.999994 | 0.00335 |
| Its idea, after all 20 steps | 0.996648 | 0.08187 |
| Which small cubes are filled | 0.999998 | 0.00196 |
| Splats | 0.999999 | 0.00132 |

The reference differs from itself by 0.00321 in the first step when it works in 32 bits instead of 16, so the Java version is as close as 16 bits allow. Such small differences grow over 20 steps; the things look alike.

## How fast?

| 1024 x 1024 on an RTX 3070 | |
|---|---:|
| Whole picture, three in a row | 20.8, 17.0 and 17.2 s |
| One step of the painter, warm | 1.8 s |
| Reading, painting and developing, for the third | 3.1 + 10.4 + 3.7 s |

The first version took 41 s. Two changes made the difference:

- **The decoder stays on the GPU**: 4 s instead of 20 s. Before, every strip of the picture went from Java to the GPU and back. The new one differs from it by
  at most 1 of 255 in any colour of a test picture.
- **The painter multiplies on the tensor cores**: 1.8 s a step instead of 3.5 s. The profile had shown matrix products in 32 bits, not the unpacking of the
  4-bit weights, which takes 0.06 s. Attention was already in 16 bits; in 32 bits, a step took 20 s.

While you pause typing, FLUX.2's words are read already, so the picture starts with the painting: a second picture of 512 x 512 took 3.3 s instead of 4.8 s. This only
happens when nothing else is at work and the GPU has 4 GB free.

Four drafts are developed together: the decoder's plan is built and its weights are copied only once for all of them, which takes 1.1 s instead of 2.1 s for the
four, with the same pixels.

An enlargement from 1024 to 2048 took 16.2 s in its first version, and takes 9.2 s now. The largest gain came from kernels that fill a table without an `if` for the last threads:
TornadoVM took that `if` as a sign that the old contents matter, and copied the empty table to the GPU first. Fewer and larger tiles, norms that are part of the convolutions, and reading the enlarger from the disk
while the scanner works did the rest. The PNG is compressed on all cores: 0.27 s instead of 1.15 s for 4096 x 4096.

A step of the sculptor took 1.0 s on an RTX 4090 at first, and takes 0.44 s now. The publishers' code took 0.47 s a step on the same GPU, with PyTorch.

- **1.0 to 0.71 s, by reading less.** 128 rows share each reading of the keys and values, not 64. Each step is also done twice, with the picture and without: without it, 4101 rows are all zeros and
  stay equal to each other in every layer, so one row that counts 4101 times gives the same numbers.
- **0.71 to 0.63 s, by reading in order.** Another kernel first puts keys and values in the order in which the tensor cores want them.
- **0.63 to 0.44 s, by doing things once.** Numbers that no step changes stay on the GPU, and both halves of a step go there as one plan.

Small pictures no longer wait for the networks. Reader, painter and developer stay on the GPU together for the next FLUX.2 picture of the same shape, up to 512 x 512:

| 512 x 512, on an RTX 3070 | Before | Now |
| --- | --- | --- |
| First picture | 11.5 s | 9.0 to 10.5 s |
| Next ones, with other words | 7.1 to 7.8 s | 2.5 to 2.9 s |
| Memory of the painter on the GPU | 4.5 GB | 3.1 GB |

A profile had shown that two thirds of such a picture went into copying the same weights to the GPU again. All three fit since the CPU works out the layers that know nothing but
the noise level: 141 million weights for a single row of numbers, which the GPU had unpacked to 32 bits. The results are remembered, because every picture of a size has the same four levels.
This needs 6.3 GB of free memory on the GPU; with less, the networks take turns as before. After a minute without orders the GPU is cleared for other programs.

With larger pictures the networks take turns, and stay in the memory of the host between pictures. Copying the painter's 2.3 GB to the GPU takes about 2 s of each picture on this computer, whose
PCIe link was found to run at generation 1 instead of 4 in all the measurements above. On a day when it ran at generation 4, a second picture took 10.6 s and four drafts 10.3 s.

The reader unpacks only the words of the prompt from its table of 151,936, in Java on the CPU. When the GPU unpacked them all, reading took 3.2 s; now it takes 1.9 s, with
1.7 GB less of the GPU, at generation 1.

A change of a 1024 x 1024 picture shows the painter two pictures at once. It now works in 16 bits between its large products, which takes 0.9 GB less of the GPU, so it
fits beside a desktop that uses 1.2 GB. It took 32.2 s, and 26.9 s for the next one, with the link at generation 1.

| 1024 x 1024 on an M3 Pro | |
|---|---:|
| Whole picture: the first, and two more later | 43.9, 42.4 and 42.6 s |
| One step of the painter, warm | 8.8 s |
| Developing, warm | 2.9 s |
| Wide picture, 1344 x 768 | 40.6 s |
| Four drafts of 512 x 512, and a large print of one | 53.7 and 54.8 s |
| A change | 93.5 s |
| A description, on the CPU | 3.4 s, and 8.7 s while the GPU painted |
| FLUX.3, with words read before: square, and wide | 81.4 and 79.4 s |
| A change with FLUX.3 | 184.4 s |

FLUX.3 is compared with diffusers and the transformers library in [`check/ref/flux3.py`](check/ref/flux3.py), with the same 4-bit weights:

| On an RTX 3070 | Cosine | Relative error |
|---|---:|---:|
| Words, after 32 layers | 1.000000 | 0.00000 |
| First step | 0.999998 | 0.00190 |
| Patches, after four steps | 0.999975 | 0.00702 |
| First step of a change | 0.999999 | 0.00130 |

With jitNN's own Metal kernels, a step of the painter took 39 s and developing 14 s. "Stop" waits for the step it is at, here up to 10 s, and longer for a change or an enlargement.

## Who works when, and where

![Three lanes, for the page, the CPU and the GPU, with time from left to right: words become numbers on the CPU, then the reader, the painter and the developer take turns on the GPU, with Java on the CPU between the steps](media/how-it-works.svg)

| Network | When it works | What it does | Where |
|---|---|---|---|
| Writer: Qwen3.5 4B | when you press "Describe it for me" | makes a description of a short idea | CPU, jinfer |
| Reader: Qwen3 4B, 27 layers | once for new words, and already while you pause typing if the GPU is free | turns the prompt into 512 rows of numbers | GPU, jitNN |
| Reader of FLUX.3: Qwen3-VL 4B, 32 layers | the same, if FLUX.3 paints | the same, in 80 rows for each 80 words begun | GPU, jitNN |
| Reader of MOSS-Image: Qwen3.5 9B | once for new words, in place of the other reader, if MOSS-Image paints | the same for MOSS-Image, a row for each word | CPU, jinfer |
| Painter: FLUX.2 klein 4B, 25 layers, MOSS-Image, 42 layers, or FLUX.3 klein, 38 layers | after the reader, four times for each picture, eight times with FLUX.3 | says where the clean picture lies, from the noise and the words | GPU, jitNN |
| Developer: decoder of FLUX.2 | last, once for each picture | turns the patches into pixels, for all painters | GPU, jitNN |
| Enlarger: encoder and decoder of FLUX.1, Kandinsky ImageSR 2B between them | when you press "Enlarge" | makes a finished picture two or four times larger | GPU, jitNN |
| Sculptor: DINOv3 ViT-H/16+, encoder of FLUX.2, TripoSplat and its decoder | when you press "Make it 3D", after the painter has painted the thing alone on black | makes a thing in space from a picture of it | GPU, jitNN |

What is not a network is plain Java on the CPU: the tokenizer, the noise, each step along the way that the painter says, the red preview, and the PNG. jitNN runs
its networks on the GPU with TornadoVM, which turns Java into GPU code; NVIDIA's cuBLAS and cuDNN do large products and convolutions, and on a Mac, kernels in Java do.

The weights stay in the memory of the host between pictures; only when you switch painters, the other painter and its reader leave. The GPU gets one network at a time,
and is cleared after it. The words of up to 16 prompts are remembered, so the same words with another seed start with the painting.

The other features use the same networks:

- **Four drafts**: the words are read once, the painter goes four steps for each draft, and the developer makes all four in one go.
- **A larger print, or a change**: the painter also sees the patches of the earlier picture in every step. This is FLUX.2, or FLUX.3 for a change if you chose it.
- **Painting a part anew**: the painter sees the earlier picture with a hole, and Java puts the rest back after each step.
- **A film**: 7 pictures between two, each from a mix of both pictures, their words and their noise, with 3 steps instead of four.

## Please note

- The pictures and the things in 3D are made up. Each PNG says inside that it is AI-generated, with its prompt and seed.
- Do not use it to deceive people, or for pictures of real people without their consent. A short word list refuses sexual prompts; it is not a safety system.
- This project is not connected to Black Forest Labs, who made FLUX.2 and FLUX.3, to OpenMOSS, who made MOSS-Image, to Kandinsky Lab, who made the enlarger, nor to VAST and Meta, who made the sculptor.

Licensed under the [Apache License 2.0](LICENSE). The networks have licences of their own, see [NOTICE](NOTICE).

More demos like this: [Java GPU AI demos](https://github.com/mikepapadim/java-gpu-ai-demos).
