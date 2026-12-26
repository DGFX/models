# Shared image model: one base for repair, inpainting and hidden areas

Clean photos of a place and one broken, masked or warped view in. The clean version of that view out.
Status: design of 2026-12-24. The call for all jobs, the training script and the layout of the pairs are built and measured with the untrained model. No LoRA is trained yet. The code is in [models/fill_and_repair](../models/fill_and_repair/README.md).

How to read the claims: numbers with a link were read in that source on 2026-12-24. "(measured)" marks what we ran ourselves on 2026-12-24. "(inferred)" marks our own conclusion or estimate. Do not compare numbers from two different papers.

The notes `fixer_with_brush.md` and `inpainting.md`, which this one mentions, come into this folder with their models. [image_to_splat.md](image_to_splat.md) is here.

## 1. Decision

- **Build on:** FLUX.2 [klein] 4B. Weights, VAE, text encoder and code are all Apache-2.0. Train on the base version, run on the distilled version with 4 steps.
- **Train ourselves:** one shared LoRA (rank 64) for repair, inpainting and hidden areas. Repair sees five pictures. The other two jobs see the first two of them. About 9,000 samples, 4.90 USD on an H100 or 6.60 USD on an L40S by our own measurement (section 5.7). The style changer continues from this LoRA but ships its own file.
- **Why:** it is the only small open editor we found that has a clean licence for every part, several input pictures, four steps and public proofs in jobs like ours ([RobotDLSS](https://arxiv.org/abs/2612.14021), and a [LoRA that empties rooms](https://arxiv.org/abs/2610.34597)).
- **For all jobs, without a test against its one rival:** [GLD](https://arxiv.org/abs/2603.22275), a multi-view model that knows the cameras, could only win at repair with photos. Section 5.9 has the three reasons why we do not test it.

### Which model for which job

| Job | Base | Input pictures | LoRA | The numbers that decide |
|---|---|---|---|---|
| (a) Brush fixer, photos of the scene exist | klein | Five: broken render, nearest clean photo, brush mask, warped photo, second clean view | Shared | [GeoFix](https://arxiv.org/abs/2612.08438), a tuned GLD, is the best fixer on paper: 20.34 dB, SyncFix 18.02. After the refit 20.18 against 18.94. But it is not public, and its full-size training stage alone costs about 500 USD (computed). We can pay about 2% of those passes |
| (b) Brush fixer, only the splat exists | klein | The same five. Clean renders of undamaged parts take the place of the photos | Shared, same file | No test of GLD or GeoFix without photos exists |
| (c) Inpainting | klein | Two: view with a green hole, finished picture of the same place | Shared, own text | The finished picture goes onto the splats by depth. klein only fills what that picture did not see. Released GLD would add drift: its views disagree by 11 to 15 px, plain renders by 5 px |
| (d) Image to splat | klein | Two: render with green holes, the user's photo | Shared, own text | GLD from one picture: 13.0 to 13.5 dB, LPIPS .54, 66 s per scene. It has no way to keep the seen pixels exactly |
| Style changer | klein | Two: canvas with green holes, shape picture | Own file, continued from the shared LoRA | Style changes every pixel. The other jobs must not |

This table has the last word over the LoRA plans in the notes `inpainting.md` (5.5, 5.7) and `image_to_splat.md` (5). Rank 64, one training run, one file. Their input pictures, pairs, pipelines and tests stay as they are. Their own LoRA plans are the way back if the shared LoRA fails its test (5.1).

**"klein paints the first view, GLD carries it to the others": only half supported.** GeoFix does fix a hole when one more view of it is given, but that view was a real photo, never a generated one. And its views agree because all of them get the same render and the same warped pixels, not because of GLD alone. klein can get the same two inputs. So this idea is not in the plan.

### What the first runs showed

All of it was measured on 2026-12-24 with the untrained model and ten made-up examples per job. They test the code, they do not rate a trained model.

- **It uses its clean pictures.** With pictures of a wrong place the repairs get much worse: LPIPS inside the mask is 0.64 instead of 0.27 (section 5.10).
- **What training must fix:** in inpainting a green hole often stays green. In hidden areas the model copies the photo without moving it into the new camera (5.10).
- **Nothing outside the mask moves,** as long as the known part is put back in every step but the last: at most 0.1 px (5.6).
- **A picture takes 0.9 to 4.4 s on an L40S.** That is cheaper per picture than on an A10, which takes 2.2 to 11.3 s (5.7).
- **The whole training costs 4.90 USD on an H100 or 6.60 USD on an L40S** (5.7).

## 2. Candidates

ImgEdit (0 to 5) and GEdit-EN (0 to 10) are general editing scores, higher is better. Unless noted they come from one table on the [Mage-Flow card](https://huggingface.co/mage-flow-community/Mage-Flow-Edit-Turbo) (community copy), so they can be compared. They say nothing about agreement between views. Elo is the [open-weights editing board](https://artificialanalysis.ai/image/leaderboard/editing/open-weights).

| Method | Date | Link | Key numbers | Code and weights | Licence (quoted) | GPU memory and time |
|---|---|---|---|---|---|---|
| **FLUX.2 [klein] 4B** (winner) | 2026-01-14 | [distilled](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | 4 steps: ImgEdit 4.01, GEdit-EN 7.72. Base, 50 steps: 3.80 and 7.08. Elo 935, last of the eight models we read there. With reference photos (RobotDLSS, real robot scenes, LPIPS / PSNR): .211 / 22.03, Qwen-Image-Edit .225 / 19.21 | Weights and LoRA training code yes | "Open weights available for commercial use under the Apache 2.0 license" | "fits in ~13GB VRAM". On an RTX 5090: 4 steps 1.2 s and 8.4 GB, base 17 s and 9.2 GB ([ComfyUI](https://docs.comfy.org/tutorials/flux/flux-2-klein), picture size not stated) |
| **SenseNova-U1.5 and U1.6 8B-MoT** (plan B) | 2026-08-19 and 2026-11-16 | [U1.5](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT), [U1.6](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), [2609.11929](https://arxiv.org/abs/2609.11929) | Own paper, U1.5: ImgEdit 4.59, GEdit-EN 8.26. With reference pictures (OmniRef-Bench) 8.15, "FLUX.2 [klein]" 6.49, Qwen-Image-Edit-2511 4.97 | Weights yes. Training code asks for 8 GPUs with 80 GB, no LoRA guide | "This model is released under the Apache 2.0 License" | 17.6B weights, 35 GB in bf16. 8 steps at 2048 px: 5.7 s and 25 GB (RTX 5090) |
| **Qwen-Image-Edit-2511** (newest Qwen editor we may use) | 2025-12-17 | [weights](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | 4.51 and 7.88 | Weights yes, LoRA trainers yes | "Qwen-Image is licensed under Apache 2.0." | 20B, 40 steps in its example. About 40 GB for the transformer in bf16 (inferred) |
| **FireRed-Image-Edit-1.1** | 2026-03-02 | [weights](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1) | Version 1.0: 4.56 and 7.94 | Weights and LoRA training code yes | Card: "license: apache-2.0" | 20B. "4.5s end-to-end generation with just 30GB VRAM" |
| **HiDream-O1-Image** | 2026-05-08 | [weights](https://huggingface.co/HiDream-ai/HiDream-O1-Image), [2605.11061](https://arxiv.org/abs/2605.11061) | Own paper: 4.14 and 7.60 | Weights yes, training code not found | "licensed under MIT License" | 8B, no VAE. 50 steps (28 for the Dev version), 18 to 20 GB |
| **Two small editors without usable files:** Z-Image-Edit and Mage-Flow-Edit-Turbo (Microsoft) | Announced, never released. July 2026 | [Z-Image page](https://github.com/Tongyi-MAI/Z-Image). [2607.19064](https://arxiv.org/abs/2607.19064), [Mage code](https://github.com/microsoft/Mage) | 4.30 and 7.57. Mage, 4 steps: 4.38 and 8.27 | Z-Image-Edit: "To be released", last change 2026-02-09. Mage: taken offline. [Issue 26](https://github.com/microsoft/Mage/issues/26) (30 Jul 2026): "Weights are no longer available on HuggingFace", no answer | Z-Image-Edit: none. Z-Image and Z-Image-Turbo are Apache-2.0 but do not edit. Mage: MIT | 6B. Mage: 4B, 1.02 s at 1024 px (A100), 18 to 20 GB |
| **GLD** (rival for repair with photos, see below) | 2026-03-23 | [weights](https://huggingface.co/SeonghuJeon/GLD), [2603.22275](https://arxiv.org/abs/2603.22275) | No editing score, it is not an editor. Same repair test: as released 16.89 dB, LPIPS .42. Tuned as GeoFix 20.34, .26 | Weights and training code yes. The tuned GeoFix is not public | Weights "apache-2.0", code MIT. 10 of 12 loader files are non-commercial | About 0.78B weights in the main stage (from the file size). "48GB+ VRAM recommended". 66 s per scene |
| **Newer, but the licence blocks us:** FLUX 3 Image Klein, Qwen-Image-2.1, MiniMax-H3-Image, Fibo 2.0 | Oct, Sep, Nov, Oct 2026 | Licence files: [FLUX 3 copy](https://huggingface.co/unsloth/flux-3-image-klein/raw/main/LICENSE.md), [Qwen 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1/raw/main/LICENSE), [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/raw/main/LICENSE) | Elo 1063, 1084, 1130, 1088 | Weights yes, FLUX 3 and Fibo behind a sign-in | FLUX 3: commercial use only below "US$5,000,000" yearly revenue, and "We may terminate this License, in whole or in part, at any time upon notice". Qwen 2.1: "Qwen RESEARCH LICENSE AGREEMENT". MiniMax: "“Excluded Territories” means the European Union, the United Kingdom, the Republic of Korea and the United States of America." Fibo: text not readable without an account | FLUX 3: 5.6B, 16 steps, 31 GB |

### Licence of every part of the winner

| Part | Licence | Where we read it |
|---|---|---|
| Transformer 4B, distilled and base | Apache-2.0, full text | `LICENSE.md` in both repos |
| VAE | "The autoencoder is released under Apache 2.0" | [flux2 code page](https://github.com/black-forest-labs/flux2) |
| Small decoder (optional) | Apache-2.0. "~1.4x faster decoding", "~1.4x less VRAM at decode time" | [card](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) |
| Text encoder Qwen3-4B | Apache-2.0, full text | [LICENSE](https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE) |
| Code | Apache-2.0 | flux2 code page, [diffusers](https://github.com/huggingface/diffusers) |
| The 9B version | "FLUX Non-Commercial License". Do not use | flux2 code page |

Our duties: ship the licence text, say what we changed, and do not use the FLUX or vendor name or logo as if they support us. List the CC BY data sources on the model page. The card does not say which data the model was trained on (not found).

### GLD and GeoFix: the one rival

[GLD](https://arxiv.org/abs/2603.22275) (23 March 2026) makes several views in one pass and gets the camera of each view. It works on the features of Depth Anything 3 Base, not on a picture VAE. [GeoFix](https://arxiv.org/abs/2612.08438) (8 December 2026) is a GLD tuned into a splat fixer: it starts from the render, gets photos warped in by depth, and needs one step.

**Licences**

| Part | Licence | Where |
|---|---|---|
| GLD weights | Apache-2.0 | [card](https://huggingface.co/SeonghuJeon/GLD) |
| GLD code | MIT. But 10 of the 12 files of its data loader say "Licensed under CC BY-NC-SA 4.0 (non-commercial use only)". We would write our own loader | [code](https://github.com/cvlab-kaist/GLD), folder `src/cut3r_data` |
| Encoder DA3-Base | Apache-2.0 | [card](https://huggingface.co/depth-anything/DA3-BASE) |
| Training data, "with a mixing ratio of 4:4:1:1" | RealEstate10K: the camera lists are CC BY 4.0, the videos belong to YouTube users. DL3DV-10K: "Creative Commons Attribution-NonCommercial 4.0 International License" plus terms of use. Hypersim: CC BY-SA 3.0. TartanAir: CC BY 4.0 | Paper, section 5.1 and appendix. [RealEstate10K](https://google.github.io/realestate10k/download.html), [DL3DV](https://github.com/DL3DV-10K/Dataset/blob/main/License.md), [Hypersim](https://github.com/apple-aiml-research/ml-hypersim), [TartanAir](https://theairlab.org/tartanair-dataset/) |
| GeoFix code and weights | Nothing published. "Code (coming soon)" | [project page](https://tanushreebanerjee.github.io/geofix/) |

So 8 of 10 training samples of GLD come from RealEstate10K and DL3DV. Our own rules exclude both. The authors still give the weights away under Apache-2.0. The klein card names no training data at all.

**Training cost.** Stated: GLD level 1 took 8 B200 GPUs and 175,000 steps, 48 samples of 8 views each. Its decoder took 8 B200 and about 170,000 steps. GeoFix: a first stage of unknown length, then 28,000 steps with 8 passes at 952 x 532, 600 pixel steps and 67,500 decoder steps. **Hours and memory are stated nowhere**, not in the papers and not in the code. For use, the GLD page recommends "48GB+ VRAM".

Our estimate (computed from the layer sizes, not measured):

| Training | Tokens per step | Work per step | On one L40S | Memory without checkpointing |
|---|---|---|---|---|
| GLD level 1 | 48 x 8 views x 1,050 = 403,000 | 2,880 TFLOP | 24 s per step, 1,160 h, 2,300 USD | about 104 GB for the public settings (7 samples per GPU) |
| GeoFix, full size stage | 8 x 12 views x 2,584 = 248,000 | 4,090 TFLOP | 34 s per step, 263 h, 524 USD | about 320 GB |
| A small training at 504 x 280, planned and not run | 2 x 12 views x 720 = 17,280 | 128 TFLOP | 1.1 s per step. 2,000 steps: 35 min, 1.17 USD | about 36 GB, fits in 48 GB |

The sum: one token costs 1.30 GFLOP plus 0.000135 GFLOP for every token in the same pass. Training costs three times a forward pass. Speed: the network of GeoFix needs 1.17 s per view on an RTX A5000 (2.28 s with everything around it). That is 33% of the peak speed of that card. The same share of an L40S is 121 TFLOP per second.

**What the papers say about each job**
- **The recipe wins, not GLD alone.** At full size released GLD, which does not see the render, has 16.89 dB and LPIPS .42. The raw render has 16.53 and .46. At 504 x 280 GLD has 17.17 dB. Tuned with the render as input it has 18.85, started from the render 20.04.
- **The released decoder is a limit.** Most of the GeoFix steps use only the first diffusion level. Fed with that level alone, the decoder rebuilds a clean photo at only 25.36 dB and LPIPS .138. With all levels it is 35.41 and .019. GeoFix trained its decoder for 67,500 steps against this.
- **A short training is not proven.** The bridge test with "4k steps" continues from about step 24,000, not from released GLD. Moving GLD to full size alone (without the render) took 5,000 steps to pass its own half-size result: 15.48 dB after 2,000 steps, 17.11 after 5,000, half size 16.86.
- **Half size is soft.** The 504 x 280 model scaled up to full size: LPIPS .360. SyncFix: .29. Even at full size GeoFix "outputs sometimes show a 14-pixel grid pattern".
- **Zoomed views break it.** With a long lens GeoFix falls to 14.07 dB, the raw render has 21.35. Normalised camera numbers alone bring it to 21.12, zoomed training views to 22.19. A brush crop is a zoom, so GLD would need both.
- **One picture is too little.** With one source view GLD reaches 13.50 dB on RealEstate10K and 13.03 on DL3DV, with four 19.00 and 17.09.

### Would a video model be better?

**Better agreement between views: yes. Better for us: no.**

| Model | Licence | Quality | Cost |
|---|---|---|---|
| [ArtiFixer](https://arxiv.org/abs/2603.00492) and [ViPFixer](https://arxiv.org/abs/2612.09748), both on a 14B video model | ArtiFixer: "for research and development only". ViPFixer: nothing published | Nerfbusters 19.83 and 21.15 dB. The image model Difix3D has 18.14 dB in the same table | ArtiFixer 8.4 frames per second on one GB300. ViPFixer 0.30 to 0.46 s per frame |
| [FixAnything](https://arxiv.org/abs/2608.23549), a LoRA on Wan 2.1 14B | Apache-2.0 | The best clean video fixer. The image-level fixer [GeoFix](https://arxiv.org/abs/2612.08438) is 1.0 to 1.4 dB better in its test | About 60 GB download. 61 frames in 31 s with 5 steps on an H100 |
| [FrameCrafter](https://arxiv.org/abs/2604.08500) (9 Apr 2026), a camera-aware LoRA on Wan 2.1 14B | Apache-2.0, code and [weights](https://huggingface.co/szqwu/FrameCrafter) | New views from six photos on DL3DV: 17.18 dB, LPIPS .223. It cannot see the broken render | One view on an RTX A6000: 22 s with 5 steps, 99 s with 25. Training: 8 GPUs with 48 GB for 192 x 336 px |
| [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano) 16B | [OpenMDW-1.1](https://openmdw.ai/license/1-1/), "ready for commercial and non-commercial use" | No repair result found | 35 steps |
| Wan 2.1 and 2.2, untrained | Apache-2.0 | No repair without training | Training a 14B model is over 5 USD (inferred) |

So the clean video models do not win, and the winners are not clean. How an image model can still agree across views:
- [Tinker](https://arxiv.org/abs/2508.14811): two views edited in one pass agree, but "significant discrepancies often arise between different image pairs".
- ViPFixer: colour error 24.4 when groups are repaired apart, 14.0 when they share a history.
- Our answer (inferred): warp a clean photo into the broken view with depth, show the clean photos, and repair views one after the other. The first finished view is an input for the next one.

## 3. Why the others lost

- **SenseNova-U1.5 and U1.6:** the strongest clean newcomer, but 4.5 times the weights. [Issue 330](https://github.com/OpenSenseNova/SenseNova-U1/issues/330) (22 Dec 2026, open): U1.6 pictures at 1024 px are still blurry and malformed. The card itself warns about "edits that involve long text or several reference images". [Issue 248](https://github.com/OpenSenseNova/SenseNova-U1/issues/248): own fine-tuning for editing gave no clear gain, no answer.
- **GLD and GeoFix:** not beaten, but not used. GeoFix is not public, and section 5.9 says why we do not tune GLD ourselves.
- **[GeoVerse](https://arxiv.org/abs/2609.35734)** (28 Sep 2026): starts from GLD and beats it. DL3DV 19.61 against 17.38 dB, about 9 s against 160 s per group. But its [code page](https://github.com/geoverse-nvs/GeoVerse) holds only a README and one picture, no licence, no weights. Useful for us: without the warped pixels as input it loses 1.8 dB, and the authors say that this feature space may miss "fine texture richness".
- **[FrameCrafter](https://github.com/szqwu/FrameCrafter) and [ReconSplat](https://huggingface.co/gpstracquadanio/reconsplat)** (28 Aug 2026): the only clean and open rivals of GLD. The first is too heavy (table above). The second makes only 256 x 256 and 256 x 448 px. Neither sees the broken render, and both were trained on DL3DV too.
- **[ViewNeXt](https://arxiv.org/abs/2612.06207) and [VGGT-Diff](https://arxiv.org/abs/2609.33253):** the first needs MiniMax-H3, whose licence excludes the European Union. The second has a research licence.
- **Qwen-Image-Edit-2511:** five times the weights and ten times the steps. RobotDLSS tested this very version: "close in LPIPS, but its scene geometry drifts", 2.8 dB behind klein. We keep it as a baseline.
- **FireRed-Image-Edit-1.1:** a bit better than Qwen-2511, same size, same cost problem.
- **[LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit) and [Turbo](https://huggingface.co/meituan-longcat/LongCat-Image-Edit-Turbo):** Apache-2.0, 6B, 8 steps, 4.45 and 7.75. Takes only one input picture, so it cannot see the clean photos.
- **HiDream-O1-Image:** [issue 13](https://github.com/HiDream-ai/HiDream-O1-Image/issues/13) reports bad results for "blur removal" and "strange black noise dots". Nothing below 28 steps.
- **Z-Image-Edit:** there is no official file. Copies uploaded by other people have no clear licence. Do not use them.
- **Mage-Flow-Edit-Turbo:** the best small editor on paper. The official weights are gone and "multi-image editing data accounts for less than 2% of our training data".
- **MiniMax-H3-Image and [P-Image](https://huggingface.co/PrunaAI/P-Image-OSS):** the licence excludes the European Union. Do not use them at all, not even as a baseline.
- **FLUX 3 Image Klein, Qwen-Image-2.1, Fibo 2.0, Ideogram 4.6, Krea 2:** no free commercial licence that we could read and accept.
- **[MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)** (11 Oct 2026, Apache-2.0, about 5B): text to image only. It uses the same VAE as klein, so our stored pairs would still fit if an editing version comes (inferred).
- **[LLaDA-Image](https://huggingface.co/inclusionAI/LLaDA-Image), [Boogu-Image-Edit](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit), [JoyAI-Image-Edit](https://huggingface.co/jdopensource/JoyAI-Image-Edit):** Apache-2.0, but one input picture only. Boogu: "Only support 1 reference image for now".
- **[Kandinsky-ImageSR-2.0-Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash)** (18 Dec 2026, MIT, one step): sharpens only, no reference pictures.
- **NVIDIA Fixer and Harmonizer, 0.6B:** commercial use allowed and 0.03 s per picture, but no clean view as input and no hole filling. The full comparison is in the note `fixer_with_brush.md`. Start with klein alone.

## 4. Search to beat the winner

All on 2026-12-24.

| Where | Query or list | Result |
|---|---|---|
| Hugging Face | Trending since 15 Aug 2026, plus the newest 1,000 repos each for image-to-image, image-text-to-image and any-to-any, sorted by likes | One new Apache-2.0 editor with several input pictures: SenseNova-U1.6. The rest is blocked by licence, takes one picture, or does not edit |
| Hugging Face | Newest repos of the klein vendor | FLUX 3 Image Klein (own licence). No new Apache-2.0 editor |
| Editing board | Open weights, all entries above klein 4B | FLUX.2 [dev], its Turbo version and 9B: non-commercial. H3, Fibo 2.0, Qwen 2.1, FLUX 3: see table |
| Web | "open-weight image editing model December 2026 Apache 2.0 multi-reference release" | Nothing newer than SenseNova-U1.6 |
| arXiv API | One LoRA for several jobs: LoRA with image editing, task interference, multi-task, mixture | Edit2Restore, ACE-LoRA, Omni-Effects. See 5.1 |
| arXiv API | "FLUX.2" or "klein" with splat or novel view words | No splat repair on klein. That gap is ours |
| Hugging Face, against GLD | Tag novel-view-synthesis: all 160 repos back to February 2025. Tags multi-view-diffusion, view-synthesis, multiview, 3dgs and nvs: all. Tags camera-control, multi-view and gaussian-splatting: newest 100 each | Only FrameCrafter and ReconSplat have a clean licence, take several posed photos and make new views |
| arXiv API, against GLD | "geometric foundation", "geometry foundation", "feature space" or "latent space of", with "novel view synthesis" or "multi-view", and "diffusion" | GeoVerse beats GLD, nothing usable is published |
| Web, against GLD | "camera-controlled multi-view diffusion model novel view synthesis open weights Apache 2.0 December 2026" | Nothing newer |

**Result:** the winner stays, and we found nothing usable that beats GLD at its own job. Look again when one of these happens: GeoFix or GeoVerse publish weights with a licence, Z-Image-Edit is released, Mage-Flow comes back, SenseNova fixes issue 330, or MOSS-Image gets an official editor.

## 5. Plan for our own version

### 5.1 One shared LoRA or three?

**Answer: one shared LoRA, with one fixed text per job, all jobs mixed from the first step.** The evidence supports this on average. It is not proven for our three jobs, so we test it once for about 0.6 USD.

| Study | Base | Jobs | One LoRA for all | One LoRA per job |
|---|---|---|---|---|
| [Edit2Restore](https://arxiv.org/abs/2601.03391) (v3, 14 Aug 2026), LPIPS, lower is better | FLUX.1 Kontext 12B | 5 kinds of image damage, told apart only by a fixed text | Better in 6 of 9 tests. "unified multi-task adaptation should be the default" | Clearly better in one: dehazing .065 against .084 |
| [Omni-Effects](https://arxiv.org/abs/2508.07981) (AAAI 2026), FVD, lower is better | CogVideoX | 14 video effects | 2041 on average, better in 8 of 14 | 2026 on average. With several small LoRAs inside one model: 1628 |
| [ACE-LoRA](https://arxiv.org/abs/2605.14948) (14 May 2026), score of 10 by a language model | **FLUX.2 [klein] 9B** | 6 edits, one is filling a panorama | All mixed 9.44. One job after the other 7.44. Untrained 5.35 | Finished LoRAs merged into one: 6.46 to 6.59 |

RobotDLSS also trains rendering and hole filling in one klein 4B model, without a comparison.

What we take from it (inferred):
1. Mixed training costs nothing on average.
2. When one job loses, it is the one that is least like the others. For us that is hidden areas. Repair and inpainting mostly copy from clean pictures. Hidden areas must also invent.
3. Never train the jobs one after the other. Never merge finished LoRAs. A new job later means a new run on the full mix.
4. Sharing saves training money and data, not GPU memory. A LoRA file is 0.13 to 0.2 GB on the same 8 GB model, so three files would also be fine at run time.

**The cheapest test that decides it** (0.55 to 0.70 USD extra, computed)
1. Start the real shared run. Balance the first 2,400 samples: 800 per job. Save. Nothing is wasted, the run goes on from here.
2. Train a second LoRA on hidden areas only, with the same 800 samples, order, rank, learning rate and seed. 8 minutes on the L40S, 0.30 USD (from our measured seconds per sample). Both sides spend the same: 2,400 samples for three jobs, or three times 800.
3. Score both on the same 200 `val` pairs for hidden areas, 4 steps, the same noise per pair. About 5 minutes and 0.15 USD per LoRA.
4. **Rule:** hidden areas gets its own LoRA only if that one has more than 3% lower LPIPS or more than 10% lower depth error inside the holes, and the 95% interval of that gain (resampled by place) stays above zero. In every other case keep one LoRA.
5. If it must split, do not start again from zero. Branch from the shared checkpoint, train 500 to 800 samples of that job alone, and ship it as a second file (0.2 to 0.4 USD).

**Repair has no such check.** It was to be a by-product of the pilot against GLD, which is not run. If repair misses its goal in section 6, train it alone on the same 800 samples (16 minutes and 0.63 USD on an L40S) and compare.

**If the pairs of one job are late,** start with the other two. Then branch that job from the shared checkpoint with 800 samples of its own. Do not wait, and do not train it on top of the shared file.

### 5.2 The input pictures

All pictures are RGB and have the same size. The order never changes. Slots 1 and 2 mean the same in every job.

| Slot | Repair: five pictures | Inpainting: two pictures | Hidden areas of one photo: two pictures |
|---|---|---|---|
| 1 | Broken render, empty pixels pure green | View with the hole in pure green | Render of the current splat from the new camera, holes pure green |
| 2 | Clean view A: the nearest photo. Without photos: the best render of an undamaged part | The finished picture of the same place. Plain green for the first picture, because none exists yet | The user's photo. Plain green when the photo itself is the target |
| 3 | Brush mask, white means "may be changed" | | |
| 4 | Clean photo warped into this camera with depth, green where unseen | | |
| 5 | Clean view B: the second photo, or the first repaired view | | |

- **Why two are enough for two jobs:** the green already marks the hole, and the known pixels are already in the render. A mask and a warp would add nothing. Two pictures cost 26 TFLOP per pass, five cost 54.
- **Two signals, never mixed:** green means "nothing is known here". White in the mask means "you may change this". Repair needs the second one, because broken pixels look as if they were known.
- **A missing picture is plain green, never left out.** In repair, empty slots 4 and 5 at random in 10 to 20% of the samples. The loader does it in 15%, for each of the two on its own.
- **Never show the untouched photo in inpainting.** It still shows the removed object, and the model would copy it back (inferred).
- **Clean views at a similar scale.** Crop and resize them, so that things are about as large as in slot 1. [MACRO](https://arxiv.org/abs/2607.03875) (abstract read) found that such models fail on close-ups because of "the scale gap between the close-up and reference views". Cropping before encoding fixes it.
- **How many clean views in repair:** RobotDLSS, filling from other views, against 8 references: 4 references -0.18 dB, 2 references -1.20 dB, 1 reference -2.52 dB, references of a wrong place worse than none. So a third clean view is the first upgrade to test. It costs 20% more time.

Fixed texts, one per job:

| Job | Text |
|---|---|
| Repair | "Repair the damage inside the mask. Use the clean views. Keep everything else." |
| Inpainting | "Fill the green area with plain background that matches the second picture. Keep everything else." |
| Hidden areas | "Fill the green areas so that they fit the photo. Keep everything else." |

- **One short description may follow,** for example "worn oak floor" or "gravel". The loader leaves it out in half of the samples, so it stays optional.
- The job texts are encoded once and stored. Only a description needs the 4B text encoder. It takes 8 GB more memory, and 0.06 s per picture on an L40S or 0.18 s on an A10 (measured). The [splat-repair study](https://github.com/aaljman/splat-repair-lora) compared written captions with one constant text: no safe PSNR gain (+0.83 dB, interval -0.20 to +1.85), a small LPIPS gain (.397 against .432).
- **Replace with a text:** flat things ("a red carpet") use the inpainting run with that description. Standing things need their own steps, see the note `inpainting.md`, section 5.4.

### 5.3 Exact recipe: several input pictures in diffusers

First read in the code at commit `e4de371` (main, 23 Dec 2026, newest release 0.43.0), then run on 2026-12-24. Where the code said something else than the first version of this section, the code won. Files: [pipeline](https://github.com/huggingface/diffusers/blob/e4de37173a69081565cd9f93feb7861351122423/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L320-L369), [inpaint pipeline](https://github.com/huggingface/diffusers/blob/e4de37173a69081565cd9f93feb7861351122423/src/diffusers/pipelines/flux2/pipeline_flux2_klein_inpaint.py#L1137), [transformer](https://github.com/huggingface/diffusers/blob/e4de37173a69081565cd9f93feb7861351122423/src/diffusers/models/transformers/transformer_flux2.py), [official trainer](https://github.com/huggingface/diffusers/blob/e4de37173a69081565cd9f93feb7861351122423/examples/dreambooth/train_dreambooth_lora_flux2_klein_img2img.py#L1703-L1772). Ours: [infer.py](../models/fill_and_repair/infer.py) for use and [train.py](../models/fill_and_repair/train.py) for training.

- **Class and argument:** `Flux2KleinPipeline`, argument `image`, a Python list of PIL pictures: five for repair, two for the other jobs. Tensors are refused.
- **What happens:** each picture is encoded alone, becomes 32 x 32 = 1,024 tokens, and is put behind the tokens of the new picture. The input pictures stay clean in every step.
- **What separates them:** every token has four numbers (T, H, W, L). Only T differs between pictures. H and W start at 0 in every picture, so equal pixels lie on top of each other.

| Tokens | T | H and W | L |
|---|---|---|---|
| Text | 0 | 0 | 0 to 511 |
| New picture | 0 | 0 to 31 | 0 |
| Slot 1, 2, 3, 4, 5 | 10, 20, 30, 40, 50 | 0 to 31 each | 0 |

**Use** (shortened from `infer.py`):
```python
pipe = Flux2KleinPipeline.from_pretrained(
    folder, text_encoder=None, tokenizer=None, dtype=torch.bfloat16
)
picture = pipe(
    # Repair. Inpainting takes [view, finished], hidden areas take [render, photo].
    # PIL, RGB, all of one size, always in this order.
    image=[render, view_a, mask, warp, view_b],
    # Both were encoded once and stored. Only the base model reads the empty one.
    prompt_embeds=texts["repair"],
    negative_prompt_embeds=texts["empty"],
    height=512,
    width=512,
    # For the 4-step model. The base model takes 50 steps and 4.0.
    num_inference_steps=4,
    guidance_scale=1.0,
    latents=noise,
    # Keeps the outside, section 5.6.
    callback_on_step_end=put_known_back,
    output_type="pt",
).images
```

**Why not `Flux2KleinInpaintPipeline`.** It gives the pictures the same T numbers, so the same LoRA would fit. The first version of this section planned with it. Its code speaks against it:
1. It reads the mask at four pixels of each block of 16 x 16 px. A thin hole between them is missed. We take the largest value of the block.
2. It puts the original latents back after the last step too. Then the outside is our own input, and the drift that we measure there is close to zero whatever the model did. We put them back in every step but the last.
3. It encodes the first picture with the green hole in it, and the VAE colours the known pixels next to the hole. On ten examples the colour outside is off by 4.0 of 255, the VAE alone gives 0.7 (measured). We fill the hole smoothly from its surroundings before we encode, then it is 1.3.
4. Its `height` and `width` do nothing for a normal picture, its default guidance is 8.0, and its own cropping ends in an error above 1 megapixel ([report](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/discussions/8), 9 Dec 2026).

**Training step.** The pipeline has no loss, so `predict` in `train.py` builds the input by hand. With the LoRA at zero, all inputs and the prediction are the same as in the stock pipeline, bit for bit: in both stages, for all three jobs, at five noise levels each (measured, command `check-step`).
```python
noisy = (1 - level) * clean + level * noise
# The tokens of the new picture come first, then those of the slots.
made = predict(pipe, noisy, slots, text, level)
# Stage 1. The weight is 3 inside the mask and 1 outside.
loss = (weight * (made - (noise - clean)) ** 2).mean()
```

The official trainer takes exactly one input picture (`--cond_image_column`). Ours takes a list, counts the mask three times and has the second stage. The LoRA sits on the default layers of the official trainer: `to_q`, `to_k`, `to_v`, `to_out.0`, `to_qkv_mlp_proj` and the output of the single blocks. At rank 64 that is 67M weights, and the saved file has 134 MB (measured).

**Traps**
1. **The mask must be as large as the other pictures.** A 256 px picture gets rows 0 to 15 and lies over the top left quarter only.
2. **T comes from the place in the list.** Same order in training and in use.
3. **Your own noise levels are shifted once more.** The levels of the four steps at 512 px are 1.0, .958, .884 and .717. What you pass as `sigmas` goes through the same shift. To get the level s, pass `1 / (1 + exp(mu) * (1 / s - 1))` with `mu = compute_empirical_mu(tokens, steps)`.
4. **The pipeline rounds 1000 x level to bf16** before it divides by 1000. The training step must round in the same way, or its predictions differ.
5. **One layout per batch.** The transformer reads the position table of the first sample only. So train with batch 1 and add up the gradients of two samples, then repair and two-picture samples can follow each other freely.
6. **Text padding is not masked** ([report on the 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/discussions/45)). Store the text with the same padding for training and use.
7. **Pictures over 1024 x 1024 px are made smaller without a word.** Our call refuses them.
8. **`del pipe` does not free a pipeline that was used.** It refers to itself, so 8 GB stay on the card until `gc.collect()`.

**Work per pass** (computed from the layer sizes in the code):

| Input pictures at 512 px | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Tokens, with text and new picture | 2,560 | 3,584 | 4,608 | 5,632 | 6,656 | 7,680 |
| TFLOP per pass | 18 | 26 | 35 | 44 | 54 | 65 |

- Five pictures at 768 px cost 2.8 times the work of 512 px, at 1024 px 6.4 times. So we crop 512 px around the damage. Measured at 768 px: 2.8 times the time of the four steps.
- **The slow report is explained.** [A user](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/discussions/20) (14 Nov 2026) needs 19 to 21 s per picture for 4 steps at 768 x 512 on an A10G, and moves the model parts between CPU and GPU for each picture. With the whole model on the card, an A10 needs 4.3 s for five pictures at 512 px (measured).

Seconds and memory are in section 5.7.

### 5.4 Shared training pairs

Same places, same split, three kinds of damage. The recipes stay in the notes of the jobs.

| Job | `train` pairs | `val` pairs | Recipe | Sources |
|---|---|---|---|---|
| Repair | 6,000 | 600 | Note `fixer_with_brush.md`, section 5.4 | Wanderland 1,500 (shipped splats are ready), uCO3D 1,500 (shipped splats are ready), own short and sparse fits 2,400, brush damage 600 |
| Inpainting | 2,000 | 200 | Note `inpainting.md`, section 5.6 | BlendedMVG 400, Wanderland photos 400, TartanAir 400, uCO3D 300, own renders 300, Megalith-10M (CC0 rows) 200 |
| Hidden areas | 1,800 | 200 | [image_to_splat.md](image_to_splat.md#training-pairs), "Training pairs" | BlendedMVG 700, Wanderland 500, TartanAir V2 400, uCO3D 200, Megalith-10M (CC0 rows) 200, `val` included |

**Rules for all three jobs**
- **One list by place: `train`, `val`, `locked`.** A place has the same word in every job.
- **`locked`, never touched before the final test:** 20 Wanderland scenes without split, test path, pose or mask tags, 4 SplatPipe captures (at least 3 rooms), 100 uCO3D objects from five whole kinds, 6 BlendedMVS places, 2 indoor TartanAir worlds.
- Over the whole run half of the samples are repair, a quarter hidden areas, a quarter inpainting. The balanced start of 5.1 counts in: after it come 3,700 of repair and 1,450 of each other job. So the run draws 4,500 of the 6,000 repair pairs, chosen by damage label. The other pairs are for training repair alone, if that is ever needed.
- **What can be shared:** scenes, cameras, depth maps, clean views and our own splat fits. Only the damage differs. The fits made for the brush fixer also give half of the inpainting pairs.
- **In 80% of the pairs recolour all pictures together,** the broken render too. Then the model cannot learn the colours of a place by heart. RobotDLSS leaves its rough render as it is, because every colour in it is wrong (without this step: LPIPS .0085 worse on real pictures). Our render is right outside the mask, so its colours must stay the guide there. In some repair pairs give the render a wrong colour only inside the mask. Then the model must read the clean views. A small extra colour noise on the photo alone, as the note `image_to_splat.md` plans, can follow on top.
- 5% of the pairs are already clean. The right answer is "change nothing".
- In repair the damaged part should be visible in at least one clean view. RobotDLSS limits its masks to such pixels, "so the model learns to move content rather than to invent it".

**How a pair is stored**
- **One zip file per pair, and one file with the facts of a place beside them.** The [model card](../models/fill_and_repair/README.md#training-pairs) shows the files. `write_pairs` in [pairs.py](../models/fill_and_repair/pairs.py) writes them and refuses what does not fit.
- **Why the facts are not in the zip files:** a Modal volume fetched our files whole, even when we read only the list at their end. To list 240 pairs of 2.9 MB took 13 to 42 s (measured). For 10,000 pairs this is 9 to 29 minutes of a paid GPU at every start (calculated). Now a start reads one small file per place.
- **Pictures are stored, not encoded pictures.** Encoding takes 15 ms per picture at 512 px and 42 ms at 768 px on an L40S. That is 7 to 9% of a training step, or about 0.50 USD over the whole run (measured). Encoded pictures would save this much, but nobody could recolour them any more.
- **The GPU should not wait.** One container fetched 6 new pairs per second from the volume with one thread and 18 with 32 threads. It loads, shrinks and recolours 23 to 37 per second when they are in its memory (both measured, on CPU containers with 4 cores). The training needs at most 1.7 per second on an L40S and 4.3 on an H100. The loader uses 16 threads and works 32 samples ahead. So one pair may take 3.7 s before an H100 waits, and 9 s before an L40S does (calculated).
- **What is open there:** no run has trained on pairs that its container never read before. In our first steps the GPU waited 0% of the time, but all pairs were in the memory already. One L40S container needed 40 s for 30 files and 60 samples, and an A100 container 2.3 s for the same. We did not find out why. `waited` in the log of the first 100 real steps will show it.
- **Outside the mask the target must equal the first picture,** pixel for pixel except for the damage. In our made-up hidden areas the first picture is a neighbour photo with another exposure. Then the target asks for a colour change that section 5.6 takes back. A pair from a lifted photo keeps the rule, because its target is put together: the lift outside the mask, the true photo with a colour gain inside it. [image_to_splat.md](image_to_splat.md#training-pairs) says how and why.
- **Not built yet:** a wrong colour only inside the mask of some repair pairs, extra colour noise on the photo alone, and pixels that do not count, for example people, number plates and lifted pixels in the wrong place. All three come with the code that builds the pairs.

### 5.5 LoRA training

What others used with paired pictures:

| Source | Base | Pairs | Rank | Learning rate | Steps |
|---|---|---|---|---|---|
| [Vendor guide](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora) (4 Jun 2026) | klein base 4B | 120, says 50 to 200 is "plenty" | 128 | 1e-4 | Best between 1,000 and 1,750, 512 px. "about an hour on an RTX 4090", 24 GB, about 0.50 USD |
| [Vendor docs](https://docs.bfl.ai/flux_2/flux2_klein_training.md) | klein 4B and 9B | over 50 | 32 | 8e-5 to 1e-4 | 2,000 to 3,000 |
| [fal outpaint LoRA](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora) (19 Jan 2026) | klein 4B | 1,000, green borders of 5 to 25% | not found | not found | not found |
| RobotDLSS (10 Dec 2026) | klein 4B | about 109M frames from about 47,000 scenes | 64 | 1e-4 | Batch 64 on eight B200, mostly 256 px short side. One step, L1 plus 2 x LPIPS on the picture |
| Edit2Restore | Kontext 12B | 32 to 128 per job, no gain from more | 64 | 1e-4 | 1,920, batch 4, 1024 px |
| ACE-LoRA | klein 9B | not found | 48 | 1e-4 | 10 rounds per job |
| [Room emptying LoRA](https://arxiv.org/abs/2610.34597) (25 Oct 2026) | klein, size not stated | 2,500 | 64 (alpha 32) | 1e-4 | 3,000, batch 4, 768 px high, one input picture, ai-toolkit. 12 hours on one RTX A5000 (24 GB) |

**What to expect.** The room LoRA is the published run that comes closest to ours. With the same 4 steps, LPIPS fell only from .170 (untrained klein) to .166. But the outline of the floor was 1.41 px off instead of 2.03 px, 31% less. So klein already looks good before training, and a small LoRA mainly repairs the geometry. We must measure both.

**Our run.** The numbers were chosen from the table above. `train.py` holds all of them.
- **Samples:** 9,000. That is 4,500 repair (five pictures) and 4,500 with two pictures (2,250 per job).
- **Size:** 512 px. The second half of the two-picture samples at 768 px, because both jobs run at 768 px.
- **Stage 1, the first 6,750 samples.** Flow matching on klein base 4B. Rank 64, alpha 64, AdamW with learning rate 1e-4 and weight decay 1e-4, gradients cut at 1.0, batch 1, two samples per update by accumulation. The noise level is drawn evenly, as in the official trainer. Loss three times higher in the mask or the green area, one weight for all jobs.
- **Stage 2, the last 2,250 samples.** Against blur. Load the LoRA into the distilled 4B, because that one runs later, and start a new optimiser. Use its four real noise levels, predict the clean picture in one step, decode with the small decoder, L1 plus 2 x LPIPS, learning rate 2e-5. Keep it only if it beats stage 1 on `val`.
- **Precision:** model and LoRA compute in bf16, as they do in use. The optimiser works on float32 copies of the LoRA, because bf16 would round a small step away.
- **A run that was stopped goes on by itself** and ends with the same weights as one that was not stopped, bit for bit. That holds with `repeatable=True`, which costs a fifth more time on an A100 and three fifths more on an L40S (measured). Without it two equal runs already differ a little, because the GPU rounds in another order.
- **Worth one comparison:** the distilled model only ever sees the levels 1.0, .958, .884 and .717. Stage 1 spreads its samples evenly over all levels.
- Save every 500 samples. Choose by LPIPS inside the mask, not by loss. The vendor: "Loss keeps dropping well past the point where the images start to overfit".
- **Start from noise first.** The stock pipeline does this and RobotDLSS works this way on the same model. Then test a start from the encoded render, for repair only. It gained almost 3 dB on a video model (ArtiFixer) and 1.2 dB on GLD (GeoFix). On klein nobody has published it.
- **Base or distilled at run time? Sources disagree, so test both** on 40 `val` views. The vendor says the distilled model "typically gives better results than the base model", and the room LoRA runs on it. The author of a [360 outpaint LoRA](https://huggingface.co/nomadoor/flux-2-klein-4B-360-erp-outpaint-lora) says "Distilled models do not produce good results in most cases". More steps on the distilled model do not help: the user from 5.3 says "Four steps is enough" and saw little change with 20 to 30 steps, at 5 to 7 times the time.

**Trainer:** our own small script on diffusers, [train.py](../models/fill_and_repair/train.py). [ai-toolkit](https://github.com/ostris/ai-toolkit) (MIT) takes at most three input pictures for this model. Its bugs with [batches over 1](https://github.com/ostris/ai-toolkit/pull/1101) and with [flips](https://github.com/ostris/ai-toolkit/pull/1119) have fixes that are not merged yet. [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) (Apache-2.0) has a klein example with rank 32.

**Known failures and what helps**

| Failure | Proof | What we do |
|---|---|---|
| Changes outside the mask, small zoom and shift | [EditDriftFix](https://github.com/einhorn13/comfyui-editdriftfix): editors "return a whole new picture", one klein edit "zoomed in by 2%" | See 5.6 |
| Colour shift | Same source | Fit colour on untouched pixels around the mask, recolour all pictures together (5.4) |
| Too smooth | GeoFix and RobotDLSS need a pixel stage | Stage 2 |
| Invents things where nothing was seen | GeoFix on FLUX.1 Fill: "invents content (e.g. a person or a painting)" | Clean views, fixed text, no free prompt |
| Ignores the warped photo | [S2D](https://arxiv.org/abs/2603.10893): 19.0 dB when it is only placed next to the render, 22.1 to 23.0 dB when blended first | Test: paste warped pixels straight into the hole of slot 1 |
| Uses wrong photos | RobotDLSS: photos of a wrong place cost 14.6 dB | Test with wrong photos, pick clean views by overlap |

**Later tests for repair, one at a time:** a third clean view, 16 learned tokens per job instead of 512 text tokens (RobotDLSS, 9% less work), the mask at 256 px with doubled H and W numbers (14% less work), and leaving empty slots out while keeping the T numbers of the others (19% less work per slot).

### 5.6 How nothing changes outside the mask

No single trick is enough. We use all five, in this order. Points 2 to 4 are inside the call, in [infer.py](../models/fill_and_repair/infer.py) and [protect.py](../models/fill_and_repair/protect.py).
1. **In training:** the mask is an input. FixAnything: 16.37 dB without, 17.65 dB with a map of what to trust. The loss also counts outside, with weight 1.
2. **In every step but the last:** put the original latents back outside the mask. The [Diffusion Templates](https://arxiv.org/abs/2604.24351) authors do the same, because the model alone "provides only soft control". It works in blocks of 16 px. After the last step nothing is put back, so that point 3 measures what the model really did.
3. **After decoding:** measure zoom and shift on untouched pixels and take them back. Fit brightness and contrast of each colour on a ring of 48 px around the mask. Then look in blocks of 64 px how much shift is left. If more than 1 px is left in a tenth of the blocks, the answer says "do not use this view". It says the same when too little is known outside the mask, when there is no texture to measure, and when the model repainted the outside.
4. **Paste:** original pixels outside. The small difference that is left at the edge is carried inwards and fades out. A soft edge between the two pictures would mix green or broken pixels back in. Outside pixels are then exactly the input.
5. **In 3D:** splats outside the region are frozen and copied byte for byte (note `fixer_with_brush.md`).

**Does the measuring work?** We changed ten pictures by known amounts (measured, command `check-measuring`):

| Planted change | Our position is off by | Error inside the mask, before and after (of 255) | Refused |
|---|---|---|---|
| Nothing | 0.00 px | 0.0, 0.0 | 0 of 10 |
| Zoom 0.95 | 0.00 px | 39.0, 4.7 | 0 of 10 |
| Shift by 12 px left and 8 px down | 0.00 px | 49.8, 2.8 | 0 of 10 |
| Colour +20, -12, +6 | 0.00 px | 12.7, 0.5 | 0 of 10 |
| Zoom, shift and colour, then noise, blur and JPEG | 0.06 px | 39.0, 13.2 | 0 of 10 |
| Bent by 0.5 px, which no zoom or shift can undo | 0.16 px | 10.7, 10.8 | 0 of 10 |
| Bent by 3 px, turned by 2 degrees, another photo, plain grey | | | 10 of 10 each |

What is left after a zoom is the blur of moving pixels twice, not a wrong place.

**What the untrained model does** (measured on 30 pictures, 5.10): zoom within 0.02%, shift at most 0.1 px, colour off by up to 17 of 255. After the correction 0.05 to 0.44 px are left. No view was refused.

**What this does not see:** everything inside the mask. A hole that stays green passes all checks.

### 5.7 GPU and cost

All prices are per second of the whole machine on Modal on 2026-12-24, with 4 cores and 16 GiB: L40S 2.31, A10 1.31, A100 40 GB 2.51 and H100 4.61 USD per hour.

**In use** (measured). The whole call, from the pictures that come in to the picture that goes out, median of five calls. The whole model stays on the card.

| Input pictures | Size | L40S | A10 |
|---|---|---|---|
| 2 | 512 px | 0.86 s, 0.00055 USD | 2.24 s, 0.00081 USD |
| 5 | 512 px | 1.63 s, 0.00104 USD | 4.25 s, 0.00154 USD |
| 2 | 768 px | 2.00 s, 0.00128 USD | 5.17 s, 0.00188 USD |
| 5 | 768 px | 4.40 s, 0.00282 USD | 11.27 s, 0.00409 USD |

The calls use 8.6 to 9.9 GB. A description needs the text encoder on the card too, then it is 16.7 GB. **Take the L40S:** it is 2.6 times faster and a third cheaper per picture.

**In training** (measured). Seconds per sample and the highest memory use, without checkpointing.

| Stage | Input pictures | Size | L40S | A100 40 GB | H100 | Memory |
|---|---|---|---|---|---|---|
| 1 | 5 | 512 px | 1.22 s | 1.03 s | 0.46 s | 30.8 GB |
| 1 | 2 | 512 px | 0.58 s | 0.52 s | 0.23 s | 20.9 GB |
| 1 | 2 | 768 px | 1.42 s | 1.17 s | 0.49 s | 33.2 GB |
| 2 | 5 | 512 px | 1.29 s | 1.09 s | 0.47 s | 33.8 GB |
| 2 | 2 | 768 px | 1.62 s | 1.32 s | 0.58 s | 40.4 GB |

L40S and A100: 260 samples in the mix of the real run, 100 each of the two most frequent kinds. H100: five samples of each kind.

| Forecast | L40S | A100 40 GB | H100 |
|---|---|---|---|
| Balanced start, 2,400 samples | 0.53 h, 1.22 USD | 0.46 h, 1.15 USD | 0.20 h, 0.94 USD |
| Whole run, 9,000 samples | 2.86 h, 6.59 USD | 2.40 h, 6.02 USD | 1.05 h, 4.85 USD |

Loading the model, saving and testing come on top.

**The card for training: H100.** It costs twice as much per hour, but it is 2.7 times as fast as the L40S, so the run costs a quarter less and is done in about an hour. This rests on five samples of each kind, so compare it with the first 100 real steps. It also has room for the text encoder. The other two cards do not: in stage 2 at 768 px the training already fills 40 of 42 GB on the A100 and 40 of 48 GB on the L40S, and the encoder for a description needs 8 GB more. Then checkpointing must be switched on, which costs about 28% more time (measured on the A100) and brings the peak down to 18 GB.

**All of it for three models:**

| Item | GPU | Time | USD |
|---|---|---|---|
| Repair pairs, with 220 own fits (inferred) | L4 | 4.2 h | 3.1 |
| Inpainting pairs and hidden-area pairs (inferred) | L4 or A10 | 2 to 3 h | 2 to 3 |
| Shared run, 9,000 samples (measured per sample) | H100 | 1.1 h | 4.9 |
| Test "one LoRA or two" (5.1) | L40S | 0.3 h | 0.6 |
| Final test, four models (inferred) | L40S | 1.5 h | 3 |

Together 14 to 15 USD, about 5 USD for each model, as long as every run is done only once. No single run comes near 10 USD: stop the shared run at 9.5 USD in any case.

**Cross-check.** The room LoRA needed 3.6 s per sample on an RTX A5000 for a picture of about 768 px with one input picture. Ours needs 1.4 s on an L40S for two input pictures at 768 px. An L40S computes about three times as fast, so the two fit (inferred).

### 5.8 What stays frozen

Transformer, VAE, small decoder, text encoder and Depth Anything 3. Only the LoRA learns.

### 5.9 The pilot against GLD is not run

The first version of this note planned a pilot, klein against GLD, for up to 4.7 USD (computed). We decided on 2026-12-24 not to run it, before any code for it was written:
1. **It could change only one use.** GLD could win at repair with the user's own photos, job (a) in section 1. All other uses keep klein in any case.
2. **It needs much new code.** The public files of GLD have no input for a render, no input for warped photos and no training for one step. 10 of the 12 files of its data loader are non-commercial, so we would have to write our own.
3. **Most of its training pictures come from collections that our rules exclude.** 8 of 10 samples are from RealEstate10K and DL3DV.

What we give up: we will not know how much better a model that knows the cameras would repair with photos.

Look again when the GeoFix authors publish weights with a licence we can use. Then nobody has to train, and a test on our `val` pairs costs about 1 USD (inferred).

### 5.10 First look at the untrained model

Ten made-up examples per job with the 4-step model and one seed (measured, command `first-look`). The photos are from BlendedMVS (Yao et al., CVPR 2020, CC BY 4.0), the damage is drawn by our code. This tests the code. It is no evaluation, and nothing here is trained.

| Job | LPIPS inside the mask, mean of ten | Sheets |
|---|---|---|
| Repair | 0.53 broken, 0.27 repaired | [1](fill_and_repair/repair_1.jpg), [2](fill_and_repair/repair_2.jpg) |
| Repair, clean pictures of a wrong place | 0.64 | [1](fill_and_repair/wrong_place_1.jpg), [2](fill_and_repair/wrong_place_2.jpg) |
| Inpainting | 0.69 | [1](fill_and_repair/inpainting_1.jpg), [2](fill_and_repair/inpainting_2.jpg) |
| Hidden areas | 0.59 | [1](fill_and_repair/hidden_areas_1.jpg), [2](fill_and_repair/hidden_areas_2.jpg) |

**Does the model ignore its clean pictures? No.** The results with the right and with the wrong place are 0.63 LPIPS apart, two seeds are only 0.19 apart. In 8 of 10 repairs it paints pieces of the wrong place into the mask, where they lie in the warped photo: a succulent into the cauldron, bread into the sculpture, a house into the gingerbread. In the other two the damage stays.

**Repair: 7 of 10 come out close to the truth.** The other three:
- The cauldron keeps the damage exactly where the warped photo is green.
- The right side of the white house is partly invented.
- The round house loses its black needles but gets roof openings that do not exist. Its LPIPS is worse than before the repair, 0.59 instead of 0.40.

**Inpainting: a hole is filled well, or it stays green.** Cauldron and bread stay green completely. Vase, succulent, gingerbread house and boots keep one or two green holes. Stone wall, sculpture, white house and round house are filled in a plausible way.

**Hidden areas: the right material in the wrong place.** The model copies the photo at the same place on the screen and does not move it into the new camera. The cauldron gets a second rim, the stone wall a second foot, and behind the succulent stands a door that this camera cannot see. Only the sculpture and the gingerbread house are good.

What follows from it (inferred): training has to teach inpainting to leave no green, and hidden areas to move the photo. Repair mostly has to learn what to do where the warped photo is empty.

**Can it learn the jobs at all? Yes.** We trained it on one pair per job until it knew these three (measured, command `overfit`: 1,200 samples at 256 px, 5.5 minutes on an L40S). LPIPS inside the mask fell from 0.54 to 0.07 in repair, from 1.00 to 0.07 in inpainting and from 1.03 to 0.13 in hidden areas ([sheet](fill_and_repair/overfit.jpg)). This proves the training code. It says nothing about new places. A shorter try before it, with 220 samples at 512 px, had already repaired the damage and filled one of two holes, but hidden areas had not improved at all (0.62 before and after). So expect hidden areas to learn slowest.

## 6. Evaluation

**Places.** The `locked` list from 5.4, opened once at the end. 200 pairs per job. All choices before that use `val`. For comparison with papers also Mip-NeRF 360, Zip-NeRF and Eyeful Tower. They are test only.

**Metrics.** Inside the mask: PSNR, SSIM, LPIPS and DreamSim, per job and per kind of damage. Geometry inside: run the same depth model on the result and on the true photo, fit one scale, report the depth error (as in the note `image_to_splat.md`). Outside, before pasting: shift in pixels and colour difference. Between views: `Agreement` and `Conflicts` of `uv run evaluate` on the repaired set. It moves each pixel into the nearest other view by depth and cameras. Blurred pictures agree easily, so read both only together with LPIPS. Seconds and GPU memory. The result in the final splat is measured in the three model notes.

**Two traps in the test.** Give every method the same pictures and masks. Run each method once with clean views of a wrong place. If the score does not fall, the model does not use the photos.

| Baseline | Link | Note |
|---|---|---|
| **Untrained start:** klein 4B, same input pictures, same text, 4 steps | [weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | the number to beat |
| Untrained klein base 4B, 40 views only | [weights](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | slow: 50 steps with two passes each. By our time per pass that is about 34 s with five pictures and 16 s with two per view on an L40S |
| No network: warped photo, holes filled by smooth interpolation | own code | GeoFix: 14.39 dB, and FLUX.1 Fill "is no better" |
| fal outpaint LoRA | [weights](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora) | Apache-2.0, hidden areas |
| Qwen-Image-Edit-2511 with the Gaussian-Splash LoRA | [weights](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Gaussian-Splash) | Apache-2.0, 20B, repair |
| FixAnything | [weights](https://huggingface.co/kvuong2711/fix-anything) | Apache-2.0, video model, repair |
| NVIDIA Fixer | [weights](https://huggingface.co/nvidia/Fixer) | commercial use allowed, repair without photos |
| SenseNova-U1.5 with its 8-step LoRA | [weights](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) | Apache-2.0, plan B |

**Clear win, for each job:** inside the mask at least 15% lower LPIPS and at least 1.0 dB more PSNR than the untrained start. For inpainting and hidden areas 5 to 15% lower LPIPS also counts, if the depth error in the holes falls by at least 20%. The reason is the room LoRA in 5.5. No job loses more than 3% LPIPS against its own LoRA (5.1).

**Kill rules**
- After the balanced start (2,400 samples, 0.9 to 1.2 USD): a job is stopped if its LPIPS in the mask is not at least 5% better than the untrained start. For inpainting and hidden areas a depth error in the holes that is 10% lower also keeps it alive. Look at the pairs first.
- If all three jobs fail, run SenseNova-U1.5 untrained on the same `val` pairs before any new training.
- If stage 2 does not beat stage 1 on `val`, ship stage 1.

## 7. Risks and open questions

1. **Nobody has published a small LoRA on klein 4B for splat repair.** RobotDLSS adds a reference network of "about 1.1B parameters", trains 176M weights inside klein and uses batches of 64 on eight B200 GPUs (its appendix A.1 and A.2). It does not state the hours. Our run is far smaller, so expect less than its numbers.
2. **Views may still disagree where no photo ever looked.** Repairing one view after the other helps, but errors of the first view are copied into all others. Check the first view before going on.
3. **The LoRA may work on the base model and not on the distilled one.** Then a view takes about 34 s with five pictures and 16 s with two instead of 2 s, and the two minute limit of the fixer is gone.
4. **Sharing may hurt one job.** The test in 5.1 decides it for hidden areas. Nobody has tested our three jobs together, and nobody has mixed samples with two and with five pictures (not found).
5. **Drift inside the mask stays invisible to us.** We can only measure zoom and shift on untouched pixels.
6. **The forecast stands on made-up pairs.** Seconds and memory are measured (5.7), but real pairs may load slower, and descriptions need the text encoder on the card. Compare the first 100 steps on real pairs with the forecast.
7. **klein 4B is no longer the best general editor.** Newer models are 100 to 200 Elo points ahead, but none of them has a licence we can use. The pairs do not depend on klein, so a later switch costs one new run.
8. **Where the training pictures of klein come from is not published.** The card says nothing about it. We rely on the Apache-2.0 licence of the weights. The owner must accept this before a product ships.
9. **The camera could still win.** klein never gets camera numbers. It must read the geometry from the warped photo. In hidden areas there is no warped photo beside the render, and untrained it copies the photo to the wrong place (5.10). If trained views still disagree by more than plain renders do (5 px in the GeoFix test), a camera-aware model is the way to go.
10. **Green may stay in a hole.** In 6 of 10 untrained inpainting examples it did, and our protections do not notice it, because they only look outside the mask. If this happens after training too, the call needs a check for it.
11. **A description in training needs an H100, or checkpointing.** Half of the samples may have one, and the text encoder takes 8 GB on the card (5.7).

## 8. Sources

All read on 2026-12-24.

GLD and its rivals: [GLD paper](https://arxiv.org/abs/2603.22275), [GLD code](https://github.com/cvlab-kaist/GLD) at commit `62b7476`, [GLD weights](https://huggingface.co/SeonghuJeon/GLD), [DA3-Base card](https://huggingface.co/depth-anything/DA3-BASE), [GeoFix project page](https://tanushreebanerjee.github.io/geofix/), [GeoVerse paper](https://arxiv.org/abs/2609.35734) and [page](https://github.com/geoverse-nvs/GeoVerse), [FrameCrafter paper](https://arxiv.org/abs/2604.08500), [code](https://github.com/szqwu/FrameCrafter) and [card](https://huggingface.co/szqwu/FrameCrafter), [ReconSplat paper](https://arxiv.org/abs/2608.28895), [code](https://github.com/visinf/reconsplat) and [card](https://huggingface.co/gpstracquadanio/reconsplat), [ViewNeXt](https://arxiv.org/abs/2612.06207), [VGGT-Diff](https://arxiv.org/abs/2609.33253). Data licences: [RealEstate10K](https://google.github.io/realestate10k/download.html), [DL3DV](https://github.com/DL3DV-10K/Dataset/blob/main/License.md), [Hypersim](https://github.com/apple-aiml-research/ml-hypersim), [TartanAir](https://theairlab.org/tartanair-dataset/).

Papers read in full or in the main parts: [RobotDLSS](https://arxiv.org/abs/2612.14021), [room emptying LoRA](https://arxiv.org/abs/2610.34597), [Edit2Restore](https://arxiv.org/abs/2601.03391), [ACE-LoRA](https://arxiv.org/abs/2605.14948), [Omni-Effects](https://arxiv.org/abs/2508.07981), [SenseNova-U1.5](https://arxiv.org/abs/2609.11929), [GeoFix](https://arxiv.org/abs/2612.08438), [ViPFixer](https://arxiv.org/abs/2612.09748), [ArtiFixer](https://arxiv.org/abs/2603.00492), [FixAnything](https://arxiv.org/abs/2608.23549), [S2D](https://arxiv.org/abs/2603.10893).

Papers read in parts: [Tinker](https://arxiv.org/abs/2508.14811), [Diffusion Templates](https://arxiv.org/abs/2604.24351), [HiDream-O1](https://arxiv.org/abs/2605.11061), [Mage-Flow](https://arxiv.org/abs/2607.19064). Abstract only: [MACRO](https://arxiv.org/abs/2607.03875).

Winner: [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [klein base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), [small decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder), [flux2 code](https://github.com/black-forest-labs/flux2), [Qwen3-4B licence](https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE), [diffusers at the pinned commit](https://github.com/huggingface/diffusers/tree/e4de37173a69081565cd9f93feb7861351122423), [ComfyUI speed page](https://docs.comfy.org/tutorials/flux/flux-2-klein), [inpaint user test](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/discussions/20), [text padding report](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/discussions/45), [crop bug report](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/discussions/8).

LoRA recipes: [vendor guide](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora), [vendor docs](https://docs.bfl.ai/flux_2/flux2_klein_training.md), [vendor example](https://docs.bfl.ai/flux_2/flux2_klein_training_example.md), [ai-toolkit](https://github.com/ostris/ai-toolkit), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [fal outpaint LoRA](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora), [360 outpaint LoRA](https://huggingface.co/nomadoor/flux-2-klein-4B-360-erp-outpaint-lora), [Gaussian-Splash LoRA](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Gaussian-Splash), [splat-repair LoRA](https://github.com/aaljman/splat-repair-lora), [EditDriftFix](https://github.com/einhorn13/comfyui-editdriftfix).

Other models, cards and licences: [SenseNova-U1.5](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT), [SenseNova-U1.6](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT), [SenseNova code](https://github.com/OpenSenseNova/SenseNova-U1), [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), [Qwen-Image-2.1 licence](https://huggingface.co/Qwen/Qwen-Image-2.1/raw/main/LICENSE), [FireRed 1.1](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1), [LongCat](https://huggingface.co/meituan-longcat/LongCat-Image-Edit), [LongCat Turbo](https://huggingface.co/meituan-longcat/LongCat-Image-Edit-Turbo), [HiDream-O1](https://huggingface.co/HiDream-ai/HiDream-O1-Image), [Z-Image](https://github.com/Tongyi-MAI/Z-Image), [Mage](https://github.com/microsoft/Mage), [Mage-Flow card copy](https://huggingface.co/mage-flow-community/Mage-Flow-Edit-Turbo), [FLUX 3 licence copy](https://huggingface.co/unsloth/flux-3-image-klein/raw/main/LICENSE.md), [MiniMax-H3 licence](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/raw/main/LICENSE), [P-Image](https://huggingface.co/PrunaAI/P-Image-OSS), [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base), [LLaDA-Image](https://huggingface.co/inclusionAI/LLaDA-Image), [Boogu](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit), [JoyAI](https://huggingface.co/jdopensource/JoyAI-Image-Edit), [Kandinsky SR Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash), [NVIDIA Fixer](https://huggingface.co/nvidia/Fixer), [FixAnything weights](https://huggingface.co/kvuong2711/fix-anything), [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano), [OpenMDW 1.1](https://openmdw.ai/license/1-1/), [editing board](https://artificialanalysis.ai/image/leaderboard/editing/open-weights).
