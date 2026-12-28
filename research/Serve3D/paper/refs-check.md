# Reference checks for the serve study

The base bibliography contains 18 entries with unique keys. Three additional records are in extra.bib. Twelve use publication DOIs. The remaining six point to the publisher, institution, or software archive. Four web and software entries use short hyperlinked labels and require the LaTeX package `hyperref`. For IEEE papers, page ranges follow the DOI registration where the freely available workshop copy differs.

## Officiating and interpretation

- [`ittf2026statutes` · 2026 ITTF Statutes](https://db.ittf.com/sites/default/files/public/2026-02/2026_Statutes_v1_consolidated_clean.pdf). Section 2.6.2 on page 41 describes the direction of the toss as nearly vertical and specifies at least 16 cm of rise after the ball leaves the free hand. Section 3.2.7.1 on page 52 describes the appeal and the role of the TTR official. Cite this document for the law and the review process.
- [`ittf2025ttr` · ITTF, Macao 2025](https://www.ittf.com/2025/04/13/enhanced-table-tennis-review-system-to-feature-at-ittf-mens-and-womens-world-cup-macao-2025/). The section on TTR features gives a maximum service toss angle of 30 degrees and describes review across camera views and replay speeds. The public text leaves the angle computation, exact release criterion, frame selection, and uncertainty unspecified. Treat broadcast decisions as references for agreement. The article header and URL encode different months, so the citation gives the year.

## Reconstruction and tracking

- [`zhang2026d4rt` · CVPR 2026](https://doi.org/10.1109/CVPR54509.2026.00693). The [authors' project page](https://d4rt-paper.github.io/) describes the point, time, and viewpoint query formulation. This entry credits the original model design.
- [`opend4rtcode` · OpenD4RT](https://github.com/Lijiaxin0111/Open-d4rt/tree/973eb25f6197085ed50ff30e4a49292c2e7370ef). The [repository README](https://github.com/Lijiaxin0111/Open-d4rt) identifies the SII RHOS Team and explicitly describes an unofficial PyTorch implementation. The link pins the implementation commit recorded by the local inference code.
- [`opend4rtweights` · released weights](https://huggingface.co/Lijiaxin0111/OpenD4RT/tree/7099b1fc760475de3b7409acd6b63f801b015d07/checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG). The [model history](https://huggingface.co/Lijiaxin0111/OpenD4RT/commits/main) identifies the 48CLIP release. The file is `checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG/opend4rt.ckpt`. [Public repository metadata](https://huggingface.co/api/models/Lijiaxin0111/OpenD4RT/tree/main/checkpoints/OpenD4RT_48CLIP_9Mix_NoCropAUG) reports 13,950,737,434 bytes and LFS SHA-256 `65936f72eb902f9a3629e25b2888e8cc2ebf87a89bee7103fe94313fb53dd179`. These identify the published object. The study's 32-frame inputs and the checkpoint's training clip length describe separate quantities.
- [`doersch2023tapir` · ICCV 2023](https://doi.org/10.1109/ICCV51070.2023.00923) locates points frame by frame and refines their trajectories over time. [`karaev2024cotracker` · ECCV 2024](https://doi.org/10.1007/978-3-031-73033-7_2) tracks points jointly. Both are background for 2D correspondence.
- [`ngo2025delta` · ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6e1e1d2e58afe1007da0bb76fac722a0-Abstract-Conference.html) addresses dense long-range 3D motion from monocular video. The ICLR proceedings page supplies the bibliographic record.
- [`wang2024dust3r` · CVPR 2024](https://doi.org/10.1109/CVPR52733.2024.01956) and [`wang2025vggt` · CVPR 2025](https://doi.org/10.1109/CVPR52734.2025.00499) give context for point maps and learned visual geometry across images. They provide no validation of a toss angle estimated from a broadcast clip.

## Ball trajectories and table tennis

- [`kyriazis2011binding` · BMVC 2011](https://doi.org/10.5244/C.25.43). [Section 4.3](https://www.bmva-archive.org.uk/bmvc/2011/proceedings/paper43/paper43.pdf#page=8) discusses the sensitivity of size-based depth and fitting projected simulated trajectories to one view. The title in the bibliography follows the DOI record. The PDF shortens its opening to “Binding Vision”.
- [`ponglertnapakorn2025ball` · CVPR Workshops 2025](https://doi.org/10.1109/CVPRW67362.2025.00609) learns 3D tennis trajectories from monocular tracks. The [paper](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Ponglertnapakorn_Where_Is_The_Ball_3D_Ball_Trajectory_Estimation_From_2D_CVPRW_2025_paper.pdf) discusses motion priors and camera viewpoints. Any claim about the identifiability or conditioning of the present short free-flight fit needs evidence from this study.
- [`voeikov2020ttnet` · CVPR Workshops 2020](https://doi.org/10.1109/CVPRW50498.2020.00450) covers 2D ball detection and event spotting in table tennis. The source videos for OpenTTGames run at 120 fps.
- [`gossard2025tt3d` · CVPR Workshops 2025](https://doi.org/10.1109/CVPRW67362.2025.00581) derives a metric anchor from a table bounce and fits projected dynamics to segmented ball tracks. A service toss before racket contact has no such table contact.
- [`kienzle2025spin` · CVPR Workshops 2025](https://doi.org/10.1109/CVPRW67362.2025.00582) learns spin and 3D trajectories in broadcast table tennis using physically informed synthetic data.
- [`rahmanian2026tt4d` · ACM Multimedia 2026](https://doi.org/10.1145/3767308.3835475) reconstructs broadcast table tennis by lifting unsegmented 2D ball tracks into 3D before temporal segmentation. See the [authors' description](https://arxiv.org/abs/2605.01234). The reference uses the published version and page numbers 8357–8366. The prior work precludes a broad priority claim for 4D table tennis reconstruction from monocular video.

## Model selection

- [`varma2006bias` · BMC Bioinformatics](https://doi.org/10.1186/1471-2105-7-91) motivates moving all tuning decisions inside the training portion of each outer fold. Article 91 is the article identifier.
- [`cawley2010overfitting` · JMLR](https://www.jmlr.org/papers/v11/cawley10a.html) explains how optimizing a noisy model-selection criterion can bias the reported performance. If the full collection informed the candidate family, report that development history alongside any nested result. The journal provides volume 11, paper 70, pages 2079–2107.


## Orbit profiles and choosing the next observation

- [Raue et al. (2009)](https://pubmed.ncbi.nlm.nih.gov/19505944/) discusses reoptimizing nuisance parameters for a fixed quantity. The paper uses a deterministic tolerance, with no conversion to a likelihood confidence set.
- [Myung and Pitt (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2743521/) motivates experiment selection for model discrimination.
- [Kiciroglu et al. (CVPR 2020)](https://doi.org/10.1109/CVPR42600.2020.00018) optimizes viewpoint for human motion capture. The matched-pair calculation here selects between a timestamp and one auxiliary image measurement.
