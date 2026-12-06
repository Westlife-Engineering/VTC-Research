"""Screen coarse hits and apply explicit title/abstract decisions to the WP3 sample."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import re

from fetch_negatives import read_jsonl, write_jsonl


INCLUDE = {
    '1xG3MN1RRW': 'Training-free general VLM visual-token sparsification, text-guided pruning representative.',
    'WkpqUVcSTy': 'Training-free video token budget through multi-rate frame selection and spatial pooling.',
    'qUZY7ymDPr': 'Instruction-aware video token pooling across short and long inputs.',
    '3Ofy2jNsNL': 'In-LLM adaptive token compression for high-resolution inputs.',
    '94d2OjTags': 'Dynamic visual granularity directly reduces sequence length for a high-resolution multimodal LMM.',
    'G9xhvGPtte': 'Joint temporal/spatial vision-token compression for long-video understanding.',
    'CKYsXi0dOV': 'Learned spatiotemporal compression into a compact video-token sequence.',
    'PxBzxO02Ef': 'Language-guided compressed visual projector for multimodal LLMs.',
    'oXxIPDjM5R': 'Progressive visual-token reduction; status sampled as author withdrawal.',
    'ym1dS37mZE': 'Visual-token grouping in image/video MLLMs; status sampled as author withdrawal.',
    'GWM98VU8cZ': 'Image-token condensation around visual anchors; isolates salience/coverage motivation.',
    '1fvPaaFuy2': 'Training-free local entropy ranking specifically compresses video visual tokens.',
    'AcnCQR2ElW': 'Learned variable-density video cubes with per-cube resampling.',
    'dT2gGWoO6m': 'Visual redundancy bottleneck and hallucination as an alternate objective.',
    'ol5VP3cO0P': 'Inference-time dynamic textual guidance for pruning vision tokens.',
    'uRBKM7Ykeh': 'Learned visual-token selection in high-resolution and multi-image VLMs.',
    'aGpSK6QH3w': 'Joint visual-token pruning and sub-layer computation skipping, hybrid allocation.',
    'UYm4DvmxBj': 'Saliency/diversity visual-token dropping representative with claimed theoretical grounding.',
    '2TK9CLwMGA': 'Pre-inference guided VLM visual-token pruning with cross-layer rationale.',
    'UDCiCnVGhq': 'Layer-wise compression inside the vision encoder, distinct placement.',
    'ElhPaYd2o1': 'Joint pixel and token compression for video VLMs, distinct multi-stage operator.',
    'X4Rcxi9588': 'Progressive pooling of frame embeddings within a long-video system.',
    'KtqZrNjvjd': 'Active keyframe selection as a lower-input-cost method for video VQA.',
    'GtlV6o1yUy': 'Selected visual representations across layers, with finer reintegration at specific layers.',
    'Acdd83rF1s': 'Question-guided visual feature pruning for efficient video VLMs.',
    'dOwmtbn6ZO': 'Dynamically changes the frames processed for efficient video understanding.',
    'gZnBI7WS1K': 'Visual-token pruning and merging in LLaVA.',
    'NmmRPUCWIA': 'Prompt-guided reduction of video visual tokens.',
    'EukM0UuqLx': 'Correlation-based patch token compression for document-understanding MLLMs.',
    '5ncdKonxd4': 'Drops successive fractions of image tokens across the language model.',
    'tNxr38vfYR': 'Summarizes visual tokens into a smaller set of registers.',
    'F4bHMojXVW': 'Adaptive video frame selection and tree representations for VLM reasoning.',
    'bx0IbCcBvO': 'Visual-token sparsification and multimodal KV-cache compression.',
    'oSJqRF0Tkg': 'Adaptive high-resolution encoding allocates visual sequence length over text-rich inputs.',
    'SOVwGa0H2c': 'Adaptive image focus at the visual input side of an MLLM.',
    'VejUqXsDYa': 'Vision token downsampler for high-resolution LLaVA.',
    '0eRJRbVG95': 'Image-token pruning driven by diagnosed changes in layer-wise visual information flow.',
    'Rx5LhMMr0c': 'Analyzes compressive projectors and proposes a compressive projector for VLM inputs.',
    '9glgMTTZb9': 'Question-aware video compression into recurrent memory tokens.',
    'wX6L6TevaQ': 'Data-driven VLM token ranking and removal.',
    'Pr3I3ewBFU': 'Adaptive input frame selection for efficiency in video-language understanding.',
    'ggRGEOgkAX': 'Gaze-guided visual-token pruning for efficient VLM inference.',
    'ulOwQZdSbT': 'Multimodal KV cache eviction, including visual-token pruning in prefill.',
    'YIP1CxHCue': 'Scene-based keyframe selection for long-video understanding.',
    '5Y8PMEeAkv': 'Prompt-aware pruning of visual tokens for efficient VLM inference.',
    'DqfKOHqzh9': 'Spatiotemporal visual-token pruning in a video grounding model.',
    'b5lCoPOvch': 'Coverage/informativeness-guided visual-token budget reduction.',
    'rIRuk4s8o4': 'Semantic-aware dynamic resolution encodes high-resolution images with fewer visual tokens.',
    'sMjESVShz3': 'Adaptive KV-cache pruning applied to multimodal hallucination mitigation.',
    'gUz6BJvePf': 'Zeroth-order gradient estimates for training-free visual token pruning.',
    '43Ycr1QZXr': 'Event-anchored frame selection to limit long-video visual input.',
    'AqCG1RUbyO': 'Posterior-guided visual-token pruning in VLMs.',
    'LLK5KSbaWI': 'Explicit visual-token pruning for robustness with reduced inference cost.',
    'U9OKWwkxuz': 'Vision-aware compression of the LVLM KV cache.',
    '7Vy620t0gt': 'Re-samples native vision features to recover information after projector compression.',
    '8fV7jcTngH': 'Compresses long video tokens via dual cross-attention.',
    'PCXobVZf6V': 'Acquires visual signals adaptively to reduce required visual tokens.',
    'KcIDfNX9ew': 'Evaluates VLM visual-token pruning against random token retaining baselines.',
    'mTR9CVXpFv': 'Diagnoses and revises visual token pruning decisions.',
    'pAgiqavopA': 'Diversity-aware pruning of video visual tokens.',
    'YVJ2V8R3ZL': 'Balances importance/diversity to prune VLM visual tokens.',
    'T4pK6ByRit': 'Progressive visual compression for native-resolution multimodal encoding.',
    'eqGluItwma': 'Combines global and local diversity to prune VLM tokens.',
    'JmdvXuMELg': 'Information-theoretic framing for visual-token selection.',
    'joo22YJkDN': 'Selects diverse and relevant video input frames.',
    'Qtskmby7SF': 'Text-guided visual-token pruning for efficient VLM inference.',
    'ihZMJuLfbi': 'Video VLM KV precision compression with targeted visual-token filtering.',
    'Vu7iQO3f9u': 'Benchmark designed specifically for visual input token compression.',
    'TWUpicQMeS': 'Multimodal KV-cache merging guided by cross-modal information flow.',
    'XtpVQ21bcY': 'Joint multimodal KV-cache pruning and video-specific structured attention.',
    'aB2pQrPXXI': 'Learns compact visual tokens to reduce the input sequence length.',
    'Rs8fLyaOer': 'Pools visual features temporally in LLaVA under multi-frame inputs.',
    'oS79Tw3G0c': 'Diagnoses how attention shrinks across VLM layers and removes affected video tokens in prefill.',
    '689MfSyeNz': 'Drops or adaptively allocates video tokens during inference based on the VLM attention distribution.',
    '4FRUNLuY54': 'Zoom-in encoding adds multi-resolution crops and image-token mean pooling manages the resulting sequence length.',
    'XQL4Pmf6m6': 'Spatial pooling perceiver explicitly reduces 3D visual tokens for a medical MLLM.',
    'LSq9ef8ANs': 'Question-conditioned frame selection and video perceiver for a video LLM.',
    'YGWxpOI6Y0': 'Adaptive pooling combines image and video representations for video-language understanding.',
    'I99GZMkRIJ': 'Hierarchical frame sampling allocates VLM video inputs using query relevance and diversity.',
    'MKXIYeLMQU': 'Concrete pruning of visual input tokens during private multimodal model fine-tuning.',
    'wARprQ4toq': 'Compresses streamed vision-token KV cache into fixed-size memory using generic queries.',
    '11VdnqNsbm': 'Condensed feature grids reduce token overhead for 3D vision-language reasoning.',
    'yBAp76dQMf': 'Learned module selects frames and predicts the number required for video QA.',
    'JHovnnY9lf': 'Coarse-to-fine video grounding uses fewer tokens per frame in the global pass.',
    'BAdePgN4uR': 'Key clip selection trades spatial resolution against duration under fixed per-video token counts.',
    'njpwWTNGj5': 'Gated residual tokenization removes redundant per-frame tokens while supporting dense video inputs.',
    '3LOcwfB4JX': 'OCR vision-language model with high-compression visual encoder and long-context text decoder.',
    'uUtIyxeBUc': 'Vision-conditioned deltas replace concatenation of visual input tokens, preserving conditioning in a compact representation.',
    'IlmqwQtY20': 'Trades dense low-resolution video evidence and adaptive high-resolution clips during multimodal inference.',
    'P61Mb28dnY': 'Compresses streaming visual context into a hierarchical KV memory for selective retrieval.',
    'ZZFNyU3ZSo': 'Task-aware layer routing prunes multimodal tokens for joint generation and understanding.',
    '3Oc8Pg7Kij': 'Head sparsification and query-conditioned visual-token pruning compress long-video context.',
    'RAUMsywTko': 'Gaze-conditioned visual inference under explicit visual-token budgets.',
    'D5sN85PDx7': 'Audio-visual question answering with question-guided pooling and explicit multimodal compression.',
    'ABRR4fwXF2': 'Task-conditioned frame selection preserves temporal evidence within bounded inputs for long-video understanding.',
    'cO1PLFtIxe': 'Test-time memory updates and selective retrieval support streaming video-language understanding under fixed memory.',
    'BOFzC3xndr': 'Reassigns visual-token budgets from a low-fps skim to grounded temporal spans in video QA.',
    'd9IJGziaLv': 'Prunes redundant visual tokens and historical frames from GUI KV caches under a fixed budget.',
    'r4FVyCSeXN': 'Learns adaptive visual-token selection with an autoencoder and Gumbel-Softmax.',
    'jvkukNvnny': 'Benchmarks visual-token redundancy and analyzes how task complexity shapes visual compressibility.',
    'cvAZKWA1HZ': 'Compresses multimodal GUI trajectories into fixed-length visual-language memory embeddings.',
    '8I8NNAcosC': 'Selects video frames according to instructed temporal grounding to limit video-LLM inputs.',
    '0ON2NUoL0C': 'Hierarchical visual retrieval constructs distinct keyframe sets for long video MLLM input.',
    '0A4iQqwwLG': 'Answer clues guide the selection of frames sent to a video LLM.',
    'avdPTUXdPG': 'Groups visual patches into region tokens and analyzes efficiency in multimodal language models; closely matches the CVPR Findings paper by title and abstract.',
    'rkTNAk3QSh': 'Fixed-size dynamically compressed visual memory replaces concatenated history frames for VLMs.',
    'aLQsPnVNnk': 'Selects a minimal subset of temporally structured episodic memories for video QA using fewer frames.',
    '4DWFxTdsW3': 'Compresses individual modalities and then jointly condenses them to a compact input sequence for an MLLM.',
    'L0dORRnUhu': 'Semantic and visual signals select relevant input frames for video-LLM comprehension.',
    'HpXGsaMPeB': 'Task-aware vision tower predicts input resolution and frame budget for video understanding.',
}

CVF_INCLUDE = {
    'DocSLM:': 'Hierarchical multimodal compressor maps each input page to a fixed-length sequence.',
    'A Comprehensive Study on Visual Token Redundancy': 'Visual-token pruning diagnosis and interventions for diffusion-based multimodal understanding models.',
    'InternVL-X:': 'Projector, shallow language-model, and input resolution visual-token compression.',
    'ReFoCUS:': 'Learned query-conditioned frame selection for video-LLMs.',
    'ForestPrune:': 'Spatial-temporal forest for sparsifying input video tokens.',
    'Object-Centric Vision Token Pruning': 'Learned object-centric visual token selector for VLM inference.',
    'VideoScaffold:': 'Adaptive streaming video event segmentation and hierarchical consolidation of segments.',
    'Efficient3D': 'Adaptive visual sequence token reduction for 3D multimodal reasoning.',
    'FastMMoE:': 'Visual token pruning based on expert routing and reduced expert activation.',
    'A Diagnostic Study of Region-Based Representations': 'Groups patch tokens into semantic regions and assesses the compression representation.',
    'OTPrune:': 'Optimal-transport distribution alignment to prune visual tokens for VLM inference.',
    'RedVTP:': 'Prunes vision tokens in diffusion-based multimodal understanding under masked-response attention.',
    'Flash-Unified:': 'Includes dynamic visual-token pruning in the understanding branch of a unified model.',
    'Frequency-Modulated Visual Restoration': 'Trains multiscale Matryoshka visual-token sets with frequency-modulated restoration.',
    'MipKV:': 'Constructs downsampled visual-token thumbnails and recomputes selected high-deviation keys and values.',
    'VSI:': 'Fuses subtitles and vision to select video inputs for longer multimodal comprehension.',
    'Myopia Rectification:': 'Multimodal video and multi-image visual KV-cache pruning with reclamation.',
    'Less is More: Token-Efficient Video-QA': 'Adaptive frame pruning lowers the visual input with semantic compensation for Video QA.',
    'HiVid-Narrator:': 'Explicit hierarchical compression of video-dominated multimodal inputs for captioning.',
    'PrismPrune:': 'Saliency and diversity signals in multi-head attention select retained VLM visual tokens.',
    'Uncertainty-Guided Graph Formulation': 'Uses uncertainty-adaptive graph structure to prune VLM visual tokens.',
    'Event-VStream:': 'Consolidates continuous visual streams into event embeddings for persistent memory and conditional generation.',
}

CVF_ADJACENT = {
    'MapGPT:': 'Sequence compression projection minimizes image tokens in a system generating maps directly from aerial images.',
    'MaMe:': 'Primarily a ViT token-merging operator, with LLaVA reasoning and captioning as transfer evaluations.',
    'GM-Skip:': 'VLM block skipping changes layer depth, with visual-token budget change unverified.',
    'Video-R4:': 'Frame retrieval and zoom expand visual evidence for reasoning. Input token reduction is unverified.',
    'Video Parallel Scaling:': 'Distributes disjoint frame subsets among parallel streams, preserving aggregate visual coverage across passes.',
    'CREM:': 'Compression-aware prompt optimization aggregates semantics for retrieval and generative comprehension. Realized downstream vision-token savings are unverified.',
    'VideoThinker:': 'Tool-using video model with temporal retrieval and zoom. Realized visual-token reduction is unverified.',
    'Visual Funnel:': 'Coarse-to-fine crop portfolio increases contextual diversity. Visual budget changes are unverified.',
    'HiViS:': 'Removes visual tokens from the drafter only in speculative decoding. Target VLM still fuses visual evidence.',
    'Entropy-Based Visual Re-perception': 'Revisits image evidence to add detail for reasoning. Net visual-token reduction is unverified.',
    'UI-AGILE:': 'Training crop resampling and decomposed GUI grounding focus on UI accuracy. Realized visual-token savings are unverified.',
    'LinkedOut:': 'Extracts world-knowledge representations for downstream video recommendation. Input visual-token reduction is unverified.',
}

CVF_EXCLUDE = {
    'AdaPerceiver:': 'Adaptivity evaluated on standalone image classification, segmentation, and depth estimation.',
    'SPOT:': 'Sparsifies redundant tokens for standalone vision Transformers.',
    'TransKV:': 'Low-rank attention weight-pair pruning across foundation models.',
    'What and Where to Adapt:': 'Parameter-efficient entropy modeling for image compression codecs.',
    'PoM:': 'General attention replacement retains an output for each input token.',
    'RVLF:': 'Reinforcement fine-tuning and visual-skeleton fusion for sign language translation.',
    'A1:': 'Early exits and action-head concurrency for vision-language-action models.',
    'Efficient Document Parsing': 'Parallel prediction accelerates output tokens in document parsing.',
    'BiomedHELIX': 'Aggregates hierarchical features for VLM biomedical classification prompt adaptation.',
    'AnyExperts:': 'Varying expert allocation retains the visual input token sequence.',
    'Overthinking Causes Hallucination:': 'Detects confounder propagation through VLM decoder layers.',
    'Vision Inference Former:': 'Injects visual semantics into generation, with no compression objective.',
    'Mitigating Object Hallucinations in LVLMs': 'Decoding-time attention redistribution addresses hallucinated outputs.',
}

ADJACENT = {
    'Song_Video-MMLU_A_Massive_Multi-Discipline_Lecture_Understanding_Benchmark_ICCVW_2025_paper.html': 'Lecture benchmark explores performance versus visual-token count. The abstract presents the benchmark as its central contribution.',
    'Cho_M3DocVQA_Multi-modal_Multi-page_Multi-document_Understanding_ICCVW_2025_paper.html': 'Multimodal document QA benchmark with retrieved pages. Candidate for retrieval-as-input-selection sensitivity only.',
    'pCx6DYN43D': 'Primary compact encoding targets long text encoded in pixel space.',
    'qPTFzmXVLd': 'Visual token semantics analysis, without a central efficiency compression intervention in the abstract.',
    '63L0Vsvpn9': 'Structured cross-image attention sparsity for TTFT, with sequence reduction unconfirmed.',
    'YpPMb1tC5N': 'Merges two decoding distributions while exploiting visual-token attention.',
    'QETk0lBdVf': 'Extends the language model context to fit more raw video tokens.',
    'EK1yOLL7GA': 'Patch pruning and merges serve adaptation and classification in a pretrained vision-language classifier.',
    'oW7T3p5wE1': 'Main contribution targets visual backbone clustering, with an LLaVA connector transfer experiment.',
    'hJlYfenRMC': 'Vision Transformer token merging with LLaVA among downstream transfer demonstrations.',
    'PVwSDvUWtr': 'Low-resolution overview and selected high-resolution crops reduce visual input at the GUI preprocessing stage.',
    '5yYQDuXzZh': 'Visual-token pruning in a vision-language-action policy. Scope sensitivity for VLA.',
    '6bvAX4PPdG': 'Selective visual evidence used during hallucination-reducing decoding. Abstract leaves realized token budget unverified.',
    'aW6yNmpnWN': 'Intermittent attention processes the full high-resolution feature sequence.',
    '7QVxGhSPYy': 'Selects vision-token semantic references to steer the output distribution; realized visual budget is unverified.',
    'PSaDYAOfvx': 'Hierarchical visual reasoning diagnosis targets language backbone knowledge with no compression experiment claimed in the abstract.',
    'Gsj3oN2Ipy': 'Image patches serve a retrieval memory for test-time adaptation of a visual classifier.',
    'tkg9XMFo0H': 'Reinjects visual memory on uncertain layers, without a token-compression contribution in the abstract.',
    'Yx9j88efei': 'Spiking architecture gates neural activity for temporal grounding, with realized visual-token reduction unverified.',
    'XzU3Xk1Xu2': 'Sparse KV reads, with a generic text-first framework and multimodal transfer.',
    '5zjsZiYEnr': 'Multimodal long-document benchmark and page retrieval-aware tuning; compression use is scope-sensitive.',
    'rjynD0Vb6N': 'Retrieves encoded multimodal segment memories; visual token counts unverified.',
    'zdKgyC2vnQ': 'Feature-to-token adapter and small VLM for autonomous driving; actual token reduction unverified.',
    'gam5LiMPKT': 'KV merging is primarily applied to collaborative decoding for visual grounding and hallucinations.',
    'okEwtOc5Go': 'Adds a high-resolution refinement branch without increasing output token count.',
    '9DSUwiYJP3': 'Compresses multimodal video memory for standalone video action detection.',
    '04ZLO7bIvu': 'Selects diagnostic keyframes to probe temporal reasoning for segmentation.',
    'CXVf8Vx2E2': 'Weights salient tokens during post-training quantization; actual token elimination is unconfirmed.',
    'mEMGL1fLOO': 'Prunes patch embeddings in the document retrieval index to save storage before any generator.',
    'mPxHWZl9bs': 'Agent explores moments and dynamically scales perception. Net visual sequence compression is unverified.',
    'bld5GVRad0': 'Reuses multimodal prefixes via a positional cache without an explicit active-token footprint reduction.',
    'Cey11tjiSv': 'Cascades lightweight prediction and conditional deeper processing in frame-based abnormal event detection.',
    'E5dqMeWgbQ': 'Learns when to invoke pixel tools and limits tool operations relative to other pixel-space reasoners.',
    'bXmsFyuQ0d': 'Adaptive visual tokenization with flexible rate. Multimodal understanding transfer and comparator budgets need confirmation.',
    'QWDFOOoV3U': 'Frame-encoder token reduction supports zero-shot temporal grounding, with MLLM integration not stated.',
    'fMaEbeJGpp': 'Cross-modal document-image retrieval improves QA, with downstream visual token budgeting not stated.',
    'abHtkQkumD': 'Context-aware attention mask in a BERT-like multimodal transformer. Sequence shortening is unverified.',
    'KBSHR4h8XV': 'Task-conditioned early fusion selects vision-language features for a robot policy.',
    'bEvI30Hb2W': 'Condenses informative video patches into fixed-size neural memory for video retrieval and answering. VLM/MLLM role is unverified.',
    'rtUjj03qZv': 'Temporal grounding filters the clip content passed into a video dialogue system; budget and baseline regime are unverified.',
    'iplOFSOzS2': 'Uses selected blind-tokens to contrast logits with full vision during hallucination-reducing decoding.',
    'FyVuLQNHVi': 'Replaces visual tokens with learnable prompt tokens while training an LMM; net visual reduction unspecified.',
    'xtp6QPnwLu': 'Fuses high-resolution features into a low-resolution representation for a diffusion policy.',
    'aClIuYLG47': 'Query-guided merging yields compact tokens for text-video retrieval.',
    'DakTqQu161': 'Merges multimodal passage representations for document retrieval.',
    '6zAIFLgayn': 'Routes hierarchical features for mathematical VLM reasoning, with token count change unspecified.',
    'lkMh48jItD': 'Elastic visual-token compressor serves the drafter in speculative decoding with a full target-model verifier.',
    'yyqbLqLhGl': 'Latent-aware visual-token compression in the drafter of a speculative-decoding VLM system.',
    't85Ni0LwjC': 'Temporal VLA visual-token pruning, with robot action as the task.',
    '1tJH2CKZZa': 'Prunes visual tokens for closed-loop robot control and reuses prior actions.',
    'brptwhUB0z': 'Visual token merging in a dedicated vision-text visual grounding architecture.',
    'oGbtnFrcLH': 'Parallel visual block encoding reduces attention cost with visual sequence length preserved.',
    'TJbfURjxyL': 'Removes visual-to-visual attention edges to improve VLM efficiency.',
    'OqXY44aClh': 'Linear attention plus agent-token aggregation, with net visual-token reduction unspecified.',
    'QkUOeLomLt': 'Prunes patches in a visual encoder used in a robot navigation policy.',
    'vdDtiQ1w8B': 'Video reward model selects frames as additional reasoning operations, with net budget change unclear.',
    'OWLcXnCFdB': 'Coarse-to-fine verification zooms on selected frames; realized comparison budget is unverified.',
    'Nn3FUBhz2p': 'Caches selected user-image patches for personalization, with generalized visual budget impact unclear.',
    'mnI8CFj2WP': 'Octree tokens compress molecular, geometric, and other 3D structures in a unified 3D autoregressive model.',
    'VK3p5dXYL6': 'Dynamic-rate joint understanding/generation tokenizer evaluated mainly on reconstruction, retrieval and classification.',
    'a4fSF5pGJq': 'Shared tokenizer for images, videos, 3D, and multimodal models; downstream classification and reconstruction are central.',
    'psLcyKiuCp': 'Processes codec bytes through an efficient sequence model for standalone video understanding.',
    'j02kh2R1W5': 'Prunes tokens in a CLIP-style contrastive classifier and cross-modal retrieval model.',
    'ojOkkp22Fa': 'Disjoint frame subsets for parallel video VLM streams. The CVPR Findings title matches.',
    'W32yu5Dgbd': 'Uses efficient key clip retrieval within a system that invokes visual program tools on harder questions.',
    'zfrb8tikzS': 'Patch selection for fine-grained retrieval alignment uses MLLM-generated captions as supervision.',
    '9qOF3zgVfa': 'Selective hierarchical memory in a dedicated visual segmentation architecture without an LLM.',
    'LF9bRCLHMW': 'Selects visual token evidence for active reasoning, with additional referenced patches and unverified budget.',
    'ypptmENxJn': 'Reads query-conditioned attention to ground GUI instructions, with realized token cost unverified.',
    'T6np2Ld3ag': 'Allocates token-group compute by layer and operation; visual-specific group pruning is not specified in the abstract.',
}

EXCLUDE = {
    'Ramos_Data_Leakage_in_Visual_Datasets_ICCVW_2025_paper.html': 'Image retrieval is used to measure train/test leakage in visual datasets.',
    'Yu_CAFE_Unifying_Representation_and_Generation_with_Contrastive-Autoregressive_Finetuning_ICCVW_2025_paper.html': 'Joint retrieval/generation training objective and embeddings; visual sequence budget is outside the stated contribution.',
    'Liu_IDMR_Towards_Instance-Driven_Precise_Visual_Correspondence_in_Multimodal_Retrieval_ICCVW_2025_paper.html': 'Instance-specific image retrieval benchmark, with crops used to construct training data.',
    'foKwWau15m': 'Image-to-text-to-image compression codec benchmark, scoped to reconstructing images.',
    'kmNqnwA4aV': 'Hybrid recurrent architecture for a full video token sequence.',
    'Z8cMacRgJn': 'Multi-scale knowledge supplements hallucination mitigation by visual alignment decoding.',
    'pWqKKSvw4E': 'Cache eviction experiments target text Llama and Qwen model families.',
    'Casarin_NAS_just_once_Neural_Architecture_Search_for_joint_Image-Video_Recognition_ICCVW_2025_paper.html': 'Architecture search for joint image/video recognition.',
    'Kim_Tuning-Free_Multi-Event_Long_Video_Generation_via_Synchronized_Coupled_Sampling_ICCVW_2025_paper.html': 'Sampling for video diffusion generation.',
    'cagNCwQEEN': 'Hybrid state-space architecture handles long raw inputs without explicit token shortening.',
    'mEACsjW10N': 'Any-to-any discrete multimodal token model, with visual sequence reduction outside the stated scope.',
    'LRizkALc84': 'Standalone self-supervised video feature learning and compressed training data loading.',
    '8VyjwyLuSl': 'Differential handling of action tokens and continuous actions in VLA policy training.',
    'hMlUGoMsEK': 'Mitigates bias by adjusting generated token logits.',
    'Wf3EbtqGdw': 'Uses reinforcement learning to generate scene graph output, with structured output accounting.',
    'vYSxXKGD0a': 'Interactive detection and tracking organizes identity memory for video observation.',
    'n0pSH3hOJA': 'Modality-aware post-training quantization changes numerical precision.',
    'IdPerHPpW3': 'Sparse codebook selection for weight quantization.',
    'jmQKr47S77': 'Activation-aware pruning of parameters in a multimodal LLM.',
    'T0em4hJCQb': 'Personalized egocentric video retrieval benchmark and query decomposition.',
    'QrTvFCa4nX': 'Rearranges tokens and extends context to accept a larger visual sequence.',
    '2veex1oOtc': 'Multimodal static quantization changes numerical precision.',
}

AMBIGUOUS = {
    'sSRSKjLki6': 'OpenReview abstract is the literal string “none”; title suggests visual-token adaptation but cannot resolve token reduction.',
}

# Freeze the two title-inspected candidate lists. Changes to the source listings
# require a new title pass before extending the title-only decisions to new rows.
TITLE_REVIEW_DIGESTS = {
    'cvpr2026-findings': 'c7a907c29f1d3ed1d9bbb28142f4c02fa3c76b240fe0dde4942f5bc11c02c8f1',
    'NeurIPS.cc/2025/Conference': '2040b85427d41881dd5b4f77f3cc3d2c7db901c86a347f5fb6665c28800eab33',
    'ICLR.cc/2025/Conference': 'cdedb2e999ca782f1113b2cf6b6917111d8a7bf9f97c9d3722c6df6f5c692ae5',
    'ICLR.cc/2026/Conference': '65ea1c0d1c68822d9cb012e06f2c040c5d4d714779ca255c4e088043be16e5c0',
}

ABSTRACT_NEGATIVE_CHECKED = set('''
FNDudoox4A Uhvy5u90UY JmXu4fk5Mm ayg1PztmXP IiwyThOFXL 33P4evE2ej HoyKFRhwMS zKFUNRH0hN dGMJ93qpfq V6AI97jJ3J p8UoIVAcU3 Opq0InLQn1 m29SV0n6DO xHMMt7r3GW CkCFoN3j4s 78NPsEq8cF 4ciEeIiIJ7 IWC6zUEVcL lE9s40eZgJ mNkPAY3kvk 63eIAvrWk4 nD5tbHBfut UiLtbLsiPU 2DD4AXOAZ8 gLkmW0cfcI 2h1siDrSMl 1L9vdc7BB5 GARbxyCV13 dYc55Hvm3p rwAEQWEqkX jZVNmDiU86 Afjf6izLvJ 7L2bpe7lfm py54X6mAEy 4HL2aiDV97 aOJh9JvGcI wNg0LibmQt yD2JMeKumt HhP9bgCugr QByW8EYEtt KLUDshUx2V 3fGwTRRudc iOy2pITOoH xrazpGhJ10 IEKQlWIN4w OXIIFZqiiN 06B23UkNid lhYCbutf5G IHRQif8VQC RDz3EPC3Lp gCCYBGGYTi TySMCLoGVl 0vtftmYQGV
owXylt8hZj 6ewsi4xi1L npBrvlYftk XFeiq8FMEF baNW94qdsU 324fOKW1wO 8o7131Lm83 zgXGNXkC0F Z1Va3Ue4GF 2jEiFTLRwX Xy5iXnFNzL NWH2pdKu2I vlOfFI9vWO pjNjlJN7up 04TRw4pYSV 8ibaVk4mU8 U3EzVIsyiP EoPsCAEYae 5wmAfwDBoi jHVJQybLXi kYUpFKqtNe 48nAxwEyQ0 JxhgSAnrsG 37mG1vvEKf FiGDhrt1JL cK0kUzocJW Z3waKPN7DG Dj1PVLU8fK 2HdZPEQUig z4rBSPep64 PageLgQlXz GcYcUE3GvY F1cN3aoAty sjGmiI49sd rwdeKOdAwY wkp57p0uhm 4UxXe3JZta lF9QXpfNHm Nx1XZWcLcW Jwgw3znxT3 vtGLtSxtqv BnYJdouhkp PnQJ24n1qq
'''.split())

ABSTRACT_NEGATIVE_CHECKED.update('''
0yLdDZMutq mCoJN10RV5 mNya9d1DA2 6TtZ1rF5hy P5ewMHpMGB T5VXF7haLt CV0xcg9Zju DztuuQCn13 CxpKHWqT1n zEdZEjNTwf 5WBphUpdmy raBRIPsdVb cIC5r0uv4n KrKHpFquOu YCoUgpYqGP
jq4eExSrjI Aobvdp3XmP jKKsBUTfy1 Ovmvu3IZAp KqdKC41nd3 K99yHy1ou6 QX0oi9Vlsg GxEyklHpWB Rr8gAjB1dX CjviBpoetJ ohedxNATR9 wvxq3qNzHB uUtIyxeBUc efLBYwunFF vhGZIMF6Cg
Z6fMBQ86XU UoW9VmZ3Ix VExNUuQAWq Su3f9U54ko yfUBcAr1Pr 6TwQVKNnYy d6mwFoLkg2 SaAzsJQECU t59aU6sg1u vrBZs2UL5n V3SwjdEGAK 2loXqTqL0s T6np2Ld3ag VwztK6dMn0 u0Luxn1MYM
IlmqwQtY20 ZhdpXY0BwV zO8LrT9Sy9 54ELLss8Nt LF9bRCLHMW CUx9KieuW9 aT4LG8c6DE ha7Cj9fKOM MaHNO7vmsj Aymp6MkZwn SPE9gJfhB9 uM3VAbVs9j OxDdAscau3 ny5Jrfhy61 RXkiFbiSvE
JwSFgHCXeg lkMh48jItD P61Mb28dnY amBzV6V3tQ ZZFNyU3ZSo I3uFqoUZ2Y YhCAjxKamC sD18KHrPbB nCDgdjH6oV uKPdSZuvUJ YsruHaTNYS yB09CcjoII Hhr220TJFh Ric2If6Xur NnCe27xT8O
EHGZhNWU10 3Oc8Pg7Kij qSJIz364pO OMdvdULJuA AQl2D8o3Ps oiz0QHejVj t85Ni0LwjC OWLcXnCFdB mzLJ1XVNNj DJRVilWlux mOFGOK6Vmo KWl9QchC1a xQIvTUL1Tf RAUMsywTko laaPiJJuAZ
GSTMBpvqGk 61OBn2aI04 7iFZ6uzILL UtEY8lF8q2 MmYiosUoay cDL8r7Ua01 1LPTTlvRZ3 EeFr1rupcx qrgQ3IrOa5 Nn3FUBhz2p OA3BXWKG9Q Ow3R7zyfYC lt5s8MElIJ xPj0mDVUmK iutupTjoZo
eMnRH5Yes3 ahHuYhA5lu mnI8CFj2WP JOhD3q112L oGbtnFrcLH Hghm8tVvbs P2m4So7HCu 5EHjQYOVjn cGn3QzyweC iuSOOkPxSm V2l1snZUoS 36xNdrIUXa IlEQ1u4CJl IfyaPN8rwX IVDKVa9UmW
DQlOn3pVvL WSkU78RTGC 76flfkkawe lfIUwqnQ8i 7JbSwX6bNL 7uhAPRVXKY SKrG579nWu dmz52Fahar KKVCWwurQQ R1HcIN90A1 YYGsM9ZHHB ZNaWGkKnFh k6AJ1N7BA2 GSWQ0Vi9Mh 4wJjkGE90n
DsnIcAm2su brptwhUB0z 2K1iI781qf wONGmN1hXL WqSEVQRlUB r5I3AnVAjE megC9sd2t0 hvBQEGgNaq D5sN85PDx7 Ba5hOI2SkF ERVvLA5BJL yyqbLqLhGl 3ZDptypV4r yOMeLIvpXq HIgMVkpk54
fyQANoXid7 sVeI9ZHyNN CuNHz3zxgm efJnaeB3vo ABRR4fwXF2 kg0sMk3Gua 0UNKgsDFPo V5PHmFqsiY ooYtHcj6LI 05SHW9ai9e Rw7HCqHhgV Ek1CztdpAB no8Ooy0vaH dTReMa95YA ybQCL0dmuB
UBLDpDcLyL or4QrWzTMD LYa2l6mBTe ZaB2fV3TYo V3412jhu1x cO1PLFtIxe AqPwApt6BP TgoOdFMIJb hqqhBFhR8k XJclc9Eabd qqlWHIjJ24 vYqAuAuV1v QkUOeLomLt OqXY44aClh gzuX4zlBTA
cpiEEnhrkM 6Yl5BJoRJB EpoJKtVxNt vdDtiQ1w8B 8H1HmGH8ua VLLcv3B2vE AXFuBS3ujj rpblsD3eXG IBvJT4BGgW QmBXLMbTSL TJbfURjxyL sQjYtFSEuZ VmojW15eRc 4nyk3MBnpP wPemGNb66V
xPQnTGh9zN lU4LPHfvaF L1VPZFbAcu lQBQdQtsdQ Zwi6DEyYzS BOFzC3xndr Wrx102d9gL FlAdTTRnWY rBj2iVyrhh FWEGmkHTJX v8md2B38MX zifQaLogHV dCEBpoWVQw lsLb0WvlqA k2nsulWyQ8
3NpBv2sYox mK1SdO7j3t jvkukNvnny Xbq80oc3IY CULACouTam TYCtNfOlfg Y5kgP4x20k e0RmOknoM4 KiSsqCpppC 78WdKlYSeO d9IJGziaLv A196is84CC WMInu1V9av uNZtg4l9dF t9yBMGV9jw
H1ofGvKeAz 6GEloHUN0V YgOY1QTEZj OqVbYxDBHV r4FVyCSeXN veHx4mmc9K Z8JNliulCr ld2bbwEvSu 38ioKDbyP7 rFAQRmjVMf 5p1Ucqfd1A iTK8BZ8i3J P0XgfEmceK QQLWwzhROL ypptmENxJn
37YGt2FawV 5SMNtmJFGa cvAZKWA1HZ yneEUGypwJ R0viKzJ70t 9rSrF0MMpO W2pqpjROnf 4ihxXIakoY 1vpiAj3LXX MHZaDAoYru wPr54hJYuF eWuRZ51gpr qPbDM5L8tE BhwgsR2wpE vUG2hpVJWR
0XQSa9CjR7 WGErZvT5jA eNIXzyFTwJ 8I8NNAcosC eyWGW4EbgG ACIyd1pJLz 1FDBJPYWCb 1tJH2CKZZa h21iXALHk6 DQ68Sqk0Js QNJjLE2Eog z5ZlUXeB20 cHILNck9eW ffyPJ4wFO4 j02kh2R1W5
HPxkDRdgMO xCAum9gOkj GW2e0VGPBb 771P34sqnn VBTYgcUn72 snbY9Uj0Gx 0ON2NUoL0C oUSQnvL8xA 6pU5ZZMHht Z68JnwwLAc ILWHV6MZOJ zj9Mm4bCAo a5TEibKZ9z a4fSF5pGJq vwqnUTh2eU
ehtVTpcjES OdKBFAmCYX CQ2n2H5x6c Eb9LZVjl13 6WS1wfLmc6 wue4blBoAx WhVkbzclCp o6Msp3XZGz dtExkh4l4z 0A4iQqwwLG qz7g2MC32U ojOkkp22Fa 3ivyHLHwPz Omo8RAEqSS 4bxBWk9fFW
BEOq3YB5WM kyfPhUTin7 QGejSAi7U4 hyyxMD3JZX dMVsdaawkE dkLto1KNFV 9JAYXdBsIU WyGZ0SjThh psLcyKiuCp VnrUsa2K6I 79qDPs7y8E IW8S0qIjTG 1y1q1D6Ly7 dIqJaNbHmP e8gdTNHjRH
KldJntSnTZ avdPTUXdPG nbjsM4zFPG POTch0RnWL ztBF43TsTg wY6kCiklVK TbLryV1dyT QfpIBMal8K a55fYJZ7HT pm8B4HZVKr GfT31twtCw b3mk8XrH9N J8lWv7WOZ5 GYWuixnyvu MmnNgk1SMc
IF4ccCwSKd SSbcfUg1Af OqqgbtAe2T ofOdN0RTDz tKO2l8oICt Er7Jkzu3ox I3DFJJbBMn QOZ7VB1cJm lJnMSEBzpa Valt8gMdfl mljFOs1n2S j0HKGS29cg 609DXrfkoA pXYwksqDyE Ikk0KRjDJ6
Mam9PS8ENb 8o7iV9l27T CuzTXLB7Jz vmqHfIKbxM VRRCTZfwzl uh6aDR1jlw 4JCtiKlS5F TPXVdBjrvU EzBRI0Llxk tlM5H8wyhc bAjzhCNUKG MWIv2vRbE9 Ogkz8NgoNC 9qOF3zgVfa oKyDZabG0I
jZrjHDqTBo 8lHWG9Isnc KQL9UuQv6k CRWd9MgCl2 q2VKSHWhAS 00F7BfXLYJ jEGH4snE99 2ViJDkymkK ZBZU3YA05J j2VN2O4ikg bbYvyKGtir rXQc3luUmj XRYg71V7QQ b88NdR21Ij EuEZsmJRRW
1EyqJNvVlh 7nFf845WBB yovHB6UuTh SUzzJbLHoj LNilmuJmF0 azZZukIriZ Ps7bqlodWu VK3p5dXYL6 iuIDQfnIy9 7WLtbB0pay MniooZbsKw xXI2L62A8K cv7EXSvOQg fzqvePtFld KFzVh70GhN
aBgX5jCTcd QQt7CuEqhS TEfnpx2DwG rsEhpeY6HE Poi2sv1K8n LFCSVVIy1x THlRC8Lb5I IAj49Jwc9l ZIRpP9nBMv qEjWihLFol qhLjdFHdXm jdu24QufJY WXFr8Tfj0J 0Jfa6ZkQLU rkTNAk3QSh
tqcOncg1va uneZYWvxnD FmichQWA5c rp51BU7LeW K3bOz7oYec hCVGAnQ7eE YHQlUgyGq8 El3Sitc09j FsfJ3lJhMJ mUiUV8qvS0 RciuBSzJcD W32yu5Dgbd DaHOgSDE5U rP4hDWP5KM FZC6MgFdiV
ueh4YWLX4n XoUJk0aDCN zyTGgLUdCb 9V59YdxNTf iGDv1e4rFY uik3mfqaBE ZbPjx41RYz 4DWFxTdsW3 ioeOm5tFDM kLzpTy4mVl VAgRyr8R5t KA9StC9l3T kDqH5KmRWR zIT4MLbjlO L0dORRnUhu
dDgoYv2f7Q CFAYmfjd4v 333I5yjKbD 8Bs3mz49Gp 3dOqgCYiqB 7pQzeFTUmE pMs714S3bi tAiQpjAZ0Z jV4JMmh2I2 T1vtzzv6vO yU1zAy8N75 UhkMZDmp4J FcZqZH0j1b Ny4MuXyoZe zfrb8tikzS
uXPvjLX3Qc dTcUXNfz2o xZq8iKnJLB pWi3tvhhmx DKOIADzbtM IqbCMSrz0x OMmgRRh5YL ZMliZK1Wh9 HpXGsaMPeB qrSYVqY367 tSRJ28Gisv 43zTdoRqY4 Uhqmmpx4Rx gwysQdBY1q 864JMkftMo
X4w1dJ2FUo HD6cS13hlh aOjy0qREsu Ty1Dflkz2J lRBfkbrLzu lZ5QAPe1E4 5Rgn6x9jGn yZiYv9ZvBV cL840F9yoG eR2IShAAor NCcx1qoh26 w5k4FfyNnP vfDJiI0dbu aTqW4s7h1z UjHe8F48eE
ocEoHCrezd Yzhi4kmIXH
'''.split())

SEED = 'iccv27-wp3-negative-sample-v1'
REPLY_LIMITS = {
    ('ICLR.cc/2025/Conference', 'reject'): 9,
    ('ICLR.cc/2025/Conference', 'withdraw'): 2,
    ('ICLR.cc/2026/Conference', 'reject'): 12,
    ('ICLR.cc/2026/Conference', 'withdraw'): 2,
    ('NeurIPS.cc/2025/Conference', 'reject'): 0,
    ('cvpr2026-findings', 'findings'): 15,
}

SAME_WORK = {
    'avdPTUXdPG': 'Li_A_Diagnostic_Study_of_Region-Based_Representations_in_Multimodal_LLMs_CVPRF_2026_paper.html',
    'ojOkkp22Fa': 'Chung_Video_Parallel_Scaling_Aggregating_Diverse_Frame_Subsets_for_VideoLLMs_CVPRF_2026_paper.html',
    'hJlYfenRMC': 'Huo_MaMe_Matrix-Based_Token_Merging_CVPRF_2026_paper.html',
}

VLM = re.compile(r'\b(?:multimodal (?:large )?(?:language|foundation) models?|large multimodal models?|multi.modal llms?|mllms?|lvlms?|vlms?|vision[ -–]language models?|video (?:large )?language models?|video llms?|llava[\w.-]*|qwen[\w.-]*[ -]?vl|internvl\w*|visual question answering|video understanding|image understanding|vision[ -–]language understanding|visual language models?)\b', re.I)


def disposition(row, title_reviewed):
    identifier = row['id'].rsplit('/', 1)[-1]
    if row['cohort'] == 'cvpr2026-findings':
        for prefix, reason in CVF_INCLUDE.items():
            if row['title'].startswith(prefix):
                return 'strict_vtc', reason, 'title-abstract-inspected'
        for prefix, reason in CVF_ADJACENT.items():
            if row['title'].startswith(prefix):
                return 'adjacent', reason, 'title-abstract-inspected'
        for prefix, reason in CVF_EXCLUDE.items():
            if row['title'].startswith(prefix):
                return 'out_of_scope', reason, 'title-abstract-inspected'
    if identifier in ADJACENT:
        return 'adjacent', ADJACENT[identifier], 'title-abstract-inspected'
    if identifier in INCLUDE:
        return 'strict_vtc', INCLUDE[identifier], 'title-abstract-inspected'
    if identifier in EXCLUDE:
        return 'out_of_scope', EXCLUDE[identifier], 'title-abstract-inspected'
    if identifier in AMBIGUOUS:
        return 'unresolved', AMBIGUOUS[identifier], 'title-abstract-inspected'
    if identifier in ABSTRACT_NEGATIVE_CHECKED:
        return 'out_of_scope', 'Title and abstract place the primary contribution outside the scope of VLM visual input compression.', 'title-abstract-inspected'
    if row['cohort'] in title_reviewed:
        return 'out_of_scope', 'Title screen places the contribution outside VLM visual input compression; informative borderline abstracts have individual reasons.', 'title-inspected'
    content = row['title'] + ' ' + row.get('abstract', '')
    if not row.get('abstract'):
        return 'unresolved', 'No official abstract retrieved for semantic verification.', 'title-only'
    if not VLM.search(content):
        return 'not_screened', 'No explicit VLM/MLLM/visual-understanding cue in title or abstract under the declared regex.', 'scope-heuristic'
    return 'not_screened', 'Has a VLM/MLLM/visual-understanding cue. Relevance has yet to be resolved individually.', 'scope-heuristic'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    candidates = read_jsonl(args.out / 'candidates.jsonl')
    title_reviewed = set()
    for cohort, expected in TITLE_REVIEW_DIGESTS.items():
        titles = sorted(f'{row["id"]}\t{row["title"]}' for row in candidates if row['cohort'] == cohort)
        if hashlib.sha256('\n'.join(titles).encode()).hexdigest() == expected:
            title_reviewed.add(cohort)
    rows = []
    strata = defaultdict(list)
    cvf_root = 'https://openaccess.thecvf.com/content/CVPR2026F/html/'
    related = {forum: cvf_root + page for forum, page in SAME_WORK.items()}
    related.update({cvf_root + page: f'https://openreview.net/forum?id={forum}' for forum, page in SAME_WORK.items()})
    for item in candidates:
        relevance, reason, provenance = disposition(item, title_reviewed)
        decision = {'id': item['id'], 'cohort': item['cohort'], 'status': item['status'], 'title': item['title'], 'relevance': relevance, 'sampled': False, 'screening_reason': reason, 'decision_basis': provenance}
        if item['id'] in related:
            decision['same_work_url'] = related[item['id']]
            decision['same_work_basis'] = 'Public author list and method identity verified; source records refer to different venue events.'
        rows.append(decision)
        if relevance == 'strict_vtc':
            strata[item['cohort'], item['status']].append(decision)
    for stratum, options in strata.items():
        limit = REPLY_LIMITS.get(stratum, len(options) if stratum[1] == 'findings' else 0)
        ordered = sorted(options, key=lambda row: hashlib.sha256(f'{SEED}:{row["id"]}'.encode()).hexdigest())
        for row in ordered[:limit]:
            row['sampled'] = True
            row['selection_rule'] = f'SHA-256({SEED}:id), ascending within {stratum}, first {limit}'
    write_jsonl(args.out / 'decisions.jsonl', rows)


if __name__ == '__main__':
    main()
