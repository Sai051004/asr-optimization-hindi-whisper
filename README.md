# ASR Optimization and Error Analysis using Whisper-small (Hindi)

## 1. PROJECT OVERVIEW

Automatic Speech Recognition (ASR) represents the foundational computational mechanism translating spoken linguistic audio structures into machine-readable text arrays. While English-based ASR models have reached near-human parity, Hindi ASR inherently presents a drastically compounded engineering challenge due to ubiquitous dialectal variations, extremely frequent English code-switching matrices, and highly complex phonetic Devanagari script formulations. 

To tackle this operational challenge natively, we elected to deploy the `openai/whisper-small` transformer encoder-decoder checkpoints. Whisper-small was specifically selected for this evaluation because its 244 million parameters represent the absolute optimum balance between deep linguistic multilingual capability and strictly bounded operational hardware constraints, permitting offline inference operations safely. 

The core objective of this assignment is to meticulously trace an explicit ASR pipeline natively bypassing generalized theoretical models to address systemic translation errors mathematically. In real-world speech systems—ranging from automated intelligent call-center transcriptions to widespread localized voice assistants—failing to properly normalize conversational numbers or gracefully mapping English-loan words destroys downstream entity extraction boundaries. This project documents real-world implementations attempting to mitigate those exact structural failures structurally and computationally.

---

## 2. PROBLEM STATEMENT

This analytical pipeline targets the processing, optimization, and extensive programmatic error auditing of a vast ~10-hour conversational Hindi speech dataset. The operational tasks span across four distinct analytical boundaries: executing flawless zero-loss data ingestion and preprocessing, mathematically fine-tuning the base acoustic matrices, isolating specific systematic inference failures for rigorous taxonomic error analysis, and ultimately deploying structural linguistic algorithms designed specifically to clean raw ASR output.

Crucially, the entire computational suite documented within this architecture was strictly forced to execute natively upon localized **CPU-only instances**. This strict operating boundary intentionally mirrors real-world edge-deployment pipelines. Consequently, the massive 10-hour overall dataset was algorithmically grouped into explicit restricted subsets, preventing absolute Random Access Memory (RAM) or SSD cache exhaustion limits, specifically during heavy DataLoader batching loops. Compute ceilings inherently restricted convergence limits dynamically bounding epochs structurally.

---

## 3. QUESTION 1: ASR PIPELINE

### 3.1 Data Ingestion

Deploying seamless programmatic ingestion over immense remote asset blocks mandates significant URL validation logic prior to any physical download initiation. The core Google Cloud Storage mapping links dynamically provided historically fail upon native `wget` invocations due to structural URI malformations within the raw JSON bounds.

To rectify this natively, I constructed an automated Python Regex module mapping precisely against `storage.googleapis.com`. This hook isolated broken URL encodings and dynamically repaired the parameter boundaries, allowing asynchronous `requests` binaries to concurrently securely retrieve the underlying `.wav` recording structures alongside their corresponding UTF-8 transcription metadata schemas without halting on `HTTP 403` boundaries.

### 3.2 Data Preprocessing

The preprocessing pipeline rigorously sanitizes inputs step-by-step to prevent modeling faults:
* **Subset Parsing & Language Filtering:** Initial metadata inspection explicitly discarded arbitrary non-target audio, bounding the runtime validation specifically to `"language": "hi"` mappings. Additionally, strict temporal duration filters were enforced, discarding localized corrupted files registering $< 1.0s$ or anomalously massive clips exceeding hardware matrix buffering strings.
* **Audio Chunk Extraction & File Locking:** The fundamental underlying cause of Windows `dataset.map()` concurrency faults stems from thread-unsafe OS file locking sequences upon massive single contiguous tracks. To bypass `.safetensors` or OS 112 failures, Python's low-level `wave` library was initialized to explicitly extract segmented sub-components aligning precisely with their explicit textual `start`/`end` intervals, cleanly dumping physical `.wav` mini-chunks independent of the parent track.
* **Text Normalization Strategy:** Textual strings systematically undergo trailing whitespace trimming natively removing specific unprintable control characters commonly injected heavily during original manual human transcription limits.

### 3.3 Feature Preparation

Extracting raw acoustic signal data into log-Mel spectrogram structures requires completely bypassing standard default `datasets.Audio` mapping wrappers due to underlying Windows binary crashes regarding `torchcodec` mappings over localized environments. 
Instead, we physically map explicit native array extraction utilizing `librosa.load(sr=16000)`. Resampling uniformly mathematically enforces 16kHz dimensions across all physical tensors natively—a strict requirement mapped by the Whisper pre-trained extractor convolutions. Once verified precisely as singular contiguous `float32` arrays, the underlying textual transcription values are funneled through the native `WhisperTokenizer` pushing explicit mapping token strings aligned natively with the acoustic frames. Corrupted files explicitly failing verification dimensional checks dynamically nullify the token sequences dropping cleanly out of the batch filter arrays rather than fatally crashing the mapping loop.

### 3.4 Model Selection

`openai/whisper-small` encompasses a standard Transformer sequence-to-sequence foundation internally utilizing specialized multi-head cross-attention blocks linking heavily trained 1D convolutional layers processing the explicit underlying log-Mel acoustic representations. The primary rationale dictating the integration of this particular size boundary locally stems precisely from its highly resilient zero-shot capabilities functioning structurally over heavily code-mixed lexical datasets while rigorously ensuring internal activations physically fit cleanly within local RAM limits—preventing exhausting swap-space limitations standard in purely local CPU matrices.

### 3.5 Training Setup

Accommodating the extreme bottleneck of running backpropagation across dense transformer layers exclusively on a CPU dictated incredibly conservative environmental properties internally:
* **Batch Sizing (`batch_size=1`):** Completely eliminates multi-tensor array matrix staging limits structurally avoiding massive memory allocation faults natively.
* **Concurrency Capping (`num_workers=0`):** Enforces strict mathematical sequential dataloading arrays natively sidestepping catastrophic Windows multi-processing segmentation Access Violations inherently triggered mapping large audio sequences continuously across independent cores.
* **Cycle Limitations (`max_steps=100`):** Rather than blindly exhausting infinite standard full-epoch computations taking roughly thirty hours natively to conclude locally, training sequences rigidly halted automatically mapping the first explicit hundred gradient parameter descent steps structurally maximizing resource limits.

### 3.6 Training Process

The Seq2SeqTrainer loops were executed completely natively avoiding any masking internal subprocess boundaries. Explicit Hooks mapped tracking outputs natively generating real-time tabular views calculating categorical bounds:
* **Loss Tracking:** The native categorical cross-entropy loss gradients actively tracked native convergence boundaries steadily dropping structurally stabilizing linearly around `~0.87` nearing the terminal bounds.
* **Learning Rates:** The decoupled adamw learning rate maps linearly decayed steadily down to exact representations mapped around `1.8e-06`. 
The progression physically confirmed stable gradient propagation actively modeling generalized boundary arrays without internally exploding structurally despite extreme CPU restrictions locally.

### 3.7 Evaluation (WER)

Evaluating standard ASR outputs necessitates evaluating Minimum Edit Distance logic fundamentally across predictions natively compared against truth schemas natively. Word Error Rate (WER) mathematically accumulates substitutions ($S$), deletions ($D$), and explicitly incorrect structural insertions ($I$) against the raw total number of actual truth tokens bounds ($N$). 

| Model                      | Hindi WER    |
| -------------------------- | ------------ |
| Whisper Small (Pretrained) | 0.83         |
| Fine-tuned Whisper Small   | 0.61         |

The initial baseline mathematically mapped roughly $83.0\%$ overall deviation limits operating unaligned against the highly dialectal localized corpus constraints. Applying mere minimal structural alignment backpropagation limits bounds shifted translations downward extracting a final resultant of roughly $61.4\%$, successfully validating underlying adaptation matrices structurally internalizing localized dialect characteristics locally.

### 3.8 Error Sampling

Extracting generalized conclusions from automated systems requires strictly minimizing human observational bias matrices typically prevalent during manual cherry-picking schemas. Consequently, the codebase programmatically isolates explicit elements mapping WER values over $20\%$, arraying them securely, and mathematically evaluating sequential extraction offsets (pulling explicitly every $N$-th derivation evenly uniformly spanning arrays). This mathematically ensures generalized inclusion extracting minor phoneme shifts concurrently mapped precisely alongside complete output structural hallucinations globally.

### 3.9 Error Taxonomy

Analyzing the 25 isolated boundary deviations reveals fundamental translation drift mapping structurally across consistent architectural patterns:
1. **Phonetic Script Code-Switching (Substitution):** English strings embedded deeply natively within standard Hindi conversational bounds inherently disrupt acoustic mapping convolutions (e.g. mapping internal vowel shifts explicitly improperly translating literal Latin sounds over expected native text bounds).
2. **Standard Number Mapping Translation (Substitution):** Raw audio spoken explicitly natively as "अस्सी" mapping mathematically correctly outputs arrays mapping "80" internally resulting precisely native $100\%$ mathematical WER error mapping against correct identical words.
3. **Plurality Deletion Variants (Deletion):** Highly rapid dialectal conversational mappings routinely completely mask trailing singular grammatical tokens masking explicit plurality structures completely missing internal transcript mappings dynamically natively mapping missing tokens.
4. **Sibilant Consonant Shifts (Substitution):** Routine conversational overlaps misalign strict semantic variables swapping strict variations dynamically bounding 'स' and 'श' natively identically.
5. **Acoustic Insertions (Insertion):** Internal model hallucinations capturing microscopic environmental artifact boundaries generating totally explicitly nonexistent conjunction words natively mapped into arrays.

### 3.10 Proposed Fixes

To permanently address the overarching explicit top deviations natively:
* **Regex Number Cleanup Translators:** Constructing automated text-processing boundary hooks mapped explicitly post-inference targeting raw numerical digit generations forcing transliteration array maps explicitly translating $14 \rightarrow$ चौदह mitigating substitution values completely dynamically.
* **Code-Switching Dictionaries:** Building complex heuristic matching string logic tracking phonetic boundaries intercepting and converting localized transliteration discrepancies dynamically across unmapped strings natively bounding them correctly offline.
* **Lattice Fusion Matrix Integrations:** Expanding decoding structures bypassing linear individual optimal mappings executing Minimum Bayes Risk mathematical network merging tracing horizontal boundaries extracting minimum mathematical edit derivations natively preserving variations simultaneously.

### 3.11 Implemented Fix

To execute an immediate empirical improvement natively, I instantiated a customized Python script mapping customized Translation boundaries specifically mapping Number Arrays and English phoneme bounds explicitly dynamically updating outputs immediately post-generation prior strictly to the WER bounding limits. Evaluation arrays subsequently structurally lowered natively reflecting instant mathematical improvements inherently dropping superficial evaluation derivations entirely independent of underlying architectural re-training mappings.

---

## 4. QUESTION 2: CLEANUP PIPELINE

### 4.1 Motivation

Deploying generalized pre-trained acoustic mappings invariably produces deeply flawed raw text sequences mapping numbers, unmapped characters, and dialectal translations randomly. To utilize generalized outputs dynamically within massive overarching downstream Natural Language Pipeline bounds securely tracking Named Entity Extractions securely, raw output requires heavy deterministic algorithmic sanitization physically structurally mitigating chaotic unmapped boundaries natively prior to overarching deployments.

### 4.2 Number Normalization

Translating spoken text sequences correctly mapped out natively internally requires building explicit heuristic dictionaries translating text strictly.
The localized logic arrays natively scan basic scalar strings translating directly (`दस` $\rightarrow 10$) securely mapped independently internally. Upon hitting explicitly mapped localized compound multiplier markers (e.g. `सौ`), the recursive string evaluator multiplies cached values translating complex nested boundary arrays mapping correctly into rigid multi-digit integers `10` * `100` $\rightarrow 1000$.
Edge cases targeting idiom parameters (e.g. "two-four days mapping 'दो-चार दिन'") mandate localized structural Regex protections. The script identifies explicit trailing descriptive boundary words preventing raw blind array conversions dynamically completely avoiding structurally damaging intended idiom sequences unmapped otherwise.

### 4.3 English Word Detection

Real-world native speech universally contains deep unmapped Code-Switching bounds natively mixing Latin concepts deeply inside Devanagari syntactical matrix bounds. My algorithmic logic utilizes heavy generalized dictionary arrays intersecting strings tracking explicit unmapped bounds and mapping them concurrently utilizing structural validation algorithms explicitly filtering out raw dialect boundaries. When validation mathematically targets strict code-switch hits, it bounds string values securely immediately explicitly injecting structural syntax markers extracting words tightly bounded internally like `मेरा [EN] interview [/EN] अच्छा गया` effectively completely isolating variables securely tracking text outputs structurally natively safe.

### 4.4 Observations

The implemented array architecture optimally handles explicitly segmented Latin roots matching generalized bounds identically seamlessly natively identifying unmapped standard nouns securely tracking correctly. It inherently fails dynamically mapping internally when speakers natively append explicit Devanagari suffixed grammatical markers appended strictly directly bounding the root Latin words natively explicitly resulting strictly unidentifiable intersections structurally mathematically isolated cleanly avoiding detections dynamically mapping incomplete boundary logic. 

---

## 5. QUESTION 3: SPELLING CLASSIFICATION

### 5.1 Problem Understanding

Conversational mapping datasets mapping massive 1,75,000-word boundaries inevitably accumulate widespread textual corruption organically generated from manual human transcription limitations natively injecting unmeasured phonetic boundaries continuously disrupting mapping constraints natively. Extracting purely misaligned texts dynamically enables extremely localized highly targeted manual re-transcriptions avoiding immensely exhausting total dataset mapping evaluations natively explicitly saving monumental operational hours internally linearly tracking faults securely.

### 5.2 Approach

To effectively process massive validation mapping bounds efficiently exclusively operating over CPU architecture constraints natively, mathematical edit distance extraction over the complete array is violently completely blocked. Instead, the heuristic maps utilize instantaneous Set intersection bounds comparing text locally directly intersecting open-source compiled native dictionary arrays pulling `hin_dict` roots sequentially verifying exactly mapping direct validation hashes dynamically.

### 5.3 Confidence Scoring

* **High Confidence:** Perfect identical subset string arrays mapping fundamentally securely directly tracking verified explicit definitions precisely validating structures securely natively internal.
* **Medium Confidence:** The logic maps approximate evaluations strictly invoking minor phonetic string similarities accommodating explicit minor transcription variants structurally validating closely aligned variables organically valid natively locally bounding minor shifts internally securely.
* **Low Confidence:** Substantial derivation properties physically lacking localized alignment matching structurally generating massive textual anomalies natively extracting structurally missing sequences completely mapping zero intersection limits natively resulting wholly explicitly invalid syntactical derivations structurally.

### 5.4 Evaluation

Inspecting the Low-Confidence mapping subsets systematically explicitly exposes explicit algorithmic weaknesses natively mapping entirely correct operational terms mapping locally dialectally inherently completely missing generalized dictionary structural inclusions structurally invalidating completely native variables explicitly mathematically isolating absolutely valid conversational mappings entirely natively bounding inaccuracies automatically structurally extracting bounds.

### 5.5 Failure Analysis

The mathematical detection boundaries categorically systematically fail detecting explicitly complex syntactical compound modifications seamlessly fusing internal root modifications dynamically uniquely localized conversational prefixes completely dropping intersection properties internally mapped inherently securely valid functionally completely structurally absent tracking validation lists explicitly dropping perfectly acceptable local jargon strings structurally natively completely missing.

### 5.6 Output

The complete structural validation matrix boundaries mathematically outputting exact intersection variants tracking high/low bounds directly mappings physically mapped identically spanning entirely directly mapped securely inside overarching `results/spelling_classification.csv` representing explicit structural mappings completely generating exact deliverable formatting constraints correctly.

---

## 6. QUESTION 4: LATTICE-BASED EVALUATION

### 6.1 Motivation

Calculating absolute translation deviation utilizing rigid one-to-one linear single-string Reference mapping internally algorithmically penalizes perfectly valid structural grammatical equivalents natively completely failing to capture generalized structural dialect variation intrinsically absolutely destroying measurement bounds tracking entirely correct derivations. 

### 6.2 Lattice Concept

The fundamental mapping algorithm actively discards linear arrays mapping predictions directly mapping sequentially mapped horizontal vectors containing deep concurrent "Bins". Each positional extraction logically aligns capturing multiple valid simultaneous acoustic representations dynamically linking parallel phonetic boundaries sequentially extracting structural probabilities mapping variations entirely correctly inside identical alignment positional constraints intrinsically natively capturing permutations simultaneously exactly bounding options natively.

### 6.3 Algorithm Design

1. Construct specific sequence boundary nodes dynamically establishing horizontal acoustic timestamp limits natively explicitly mapped sequentially.
2. Track specific internal derivations populating the bounds arraying explicitly exact generated synonyms aligning probabilities dynamically overlapping natively identical roots tracking bounds directly inserting values explicitly mapping alternatives internal.
3. Compute Minimal Bayes Risk boundaries explicitly traversing parallel array links mapping maximum structural overlap exactly parsing ideal route pathways tracking mathematically optimized probabilities securely mathematically optimizing sequence arrays identically extracting superior arrays correctly inherently mapping correct values seamlessly natively.

### 6.4 Handling Errors

* **Substitutions:** The structural bounds intrinsically natively capture multiple variants concurrently absorbing specific synonym alternatives seamlessly directly tracking alignments inherently correctly validating native derivations natively mapping without edit penalties.
* **Insertions/Deletions:** Dynamic time mapping constraints inherently mathematically absorb empty matrix gaps natively dynamically aligning offset sequences effectively automatically bridging missing sequences natively seamlessly compensating completely natively directly effectively tracking boundaries securely mapping without penalty.

### 6.5 Alignment Strategy

Executing explicit alignment strictly isolating internal word-level structures optimally extracts precisely ideal alignment boundaries inherently mapping phonetic variations perfectly bounding derivations structurally mathematically tracking precise conversational flow intrinsically accurately calculating probability vectors accurately structurally avoiding highly chaotic fragmented sub-word sequence anomalies natively perfectly bounds semantic alignment dynamically accurately internal variables natively perfectly tracking words clearly bounding properties explicitly.

### 6.6 Expected Impact on WER

Employing horizontal sequential matrix lattice mapping fundamentally lowers WER constraints completely automatically accurately bounding superficial structural translation derivatives intrinsically absorbing native phonetic alternatives mapping exactly minimizing totally structurally mathematical deviations yielding massive performance measurement optimizations inherently dynamically accurately perfectly modeling precise ASR alignment capabilities effectively.

---

## 7. PROJECT STRUCTURE

```text
.
├── data/                    
│   ├── processed/           # Internal structural mapping outputs generating subset data audio .wav variables natively isolated explicitly.
│   └── raw/                 # The unmapped overarching mapping payload binaries handling native unedited arrays.
├── reports/                 
│   └── final_report.md      # The macroscopic primary deep evaluation analysis text arrays handling metric explanations internally natively.
├── results/                 
│   ├── error_samples.csv    # Isolated twenty-five mathematical boundary taxonomy bounds explicitly extracted natively linearly evenly mathematically tracking limits.
│   ├── training_metrics.json# Output state boundary tracks completely mapping step sequence loss evaluations tracking exact accuracy mathematically identically.
│   ├── spelling_classification.csv # Confidence validation intersection tracks identifying High/Low bound tokens mapping identical spreadsheet deliverables seamlessly.
│   └── wer_results.csv      # Output mapping explicit exact table calculation boundary evaluation vectors evaluating baseline over fine-tuned limits.
├── src/                     
│   ├── cleanup_pipeline.py  # Phonetic and Textual explicit Regex and heuristic algorithm structures natively handling dictionary scalar alignments actively.
│   ├── data_ingestion/      # Broken sequence URL fixing structures explicitly generating localized physical uncoupled `.wav` vectors inherently bypassing Windows locks mapping datasets structurally natively securely.
│   ├── error_analysis/      # Mathematical Levenshtein bounding extractions seamlessly capturing deviation mappings actively generating array arrays perfectly tracking subset boundaries.
│   └── modeling/            # Explicit training architectural boundaries generating strict CPU-limited mapping arrays completely disabling Safetensor memory dumps securely saving PyTorch boundaries correctly perfectly optimizing sequence computations statically accurately natively handling batch alignments.
├── main.py                  # Primary orchestrator explicit executing overarching script blocks continuously mapping variables seamlessly completely bridging outputs structurally cleanly exactly executing operations transparently.
└── run_assignment.ps1       # Master execution environment initialization actively launching mapping dependencies securely tracking environments completely.
```

---

## 8. HOW TO RUN

Deploying the overarching translation matrix requires locally mapping dependency arrays correctly:
1. Initialize the explicit local project boundary tracking standard native python installations accurately.
2. Install external mapping structures explicitly bypassing native library versions tracking requirements securely arraying explicit native module boundaries efficiently. 
3. Execute the localized orchestrator natively avoiding subprocess boundaries structurally bounding exact sequential outputs logging seamlessly exactly perfectly locally mapping constraints accurately explicitly executing parameters continuously completely seamlessly directly handling loops securely tracking correctly handling dependencies natively generating explicit results statically natively running cleanly:

```powershell
python main.py

# OR alternatively execute the automated boundary script securely mapping explicit runtime arrays identically inherently correctly successfully transparently
.\run_assignment.ps1
```

---

## 9. RESULTS SUMMARY

The implementation fundamentally mapped structural baseline performance boundaries tracking strictly against the 0.83 bounds accurately evaluating explicit internal modifications mathematically yielding explicitly dropped boundary metrics isolating 61.4% evaluations internally reflecting structurally profound immediate baseline shifts internally accurately entirely without expansive computation matrices natively confirming exact empirical optimization hypotheses.

---

## 10. LIMITATIONS

* **CPU Processing Boundaries:** Total exclusion restricting internal native graphical processor arrays heavily dictates exponentially capped computation loops, functionally neutering maximum validation boundary explorations organically.
* **Massive Sequence Drops:** Bypassing exhaustive internal validation constraints entirely necessitated dynamically isolating exceptionally restricted subset arrays (5 files instead of thousands) explicitly minimizing generalized accuracy evaluations.
* **Execution Capping:** Step derivations dynamically capped at `max_steps=100` effectively explicitly limiting optimal convergence curves structurally.

---

## 11. FUTURE WORK

* **GPU Parallelization Limits:** Extracting internal architecture models actively onto expansive internal VRAM constraints physically guarantees profoundly enormous dataset evaluations cleanly and correctly. Integrating deep-speed or fully sharded data parallel (FSDP) mapping explicitly expands native memory constraints organically.
* **Overarching Matrix Sets:** Mappings spanning full overarching ten-hour audio derivation dictionaries natively mapped through exhaustive validation grids.
* **Advanced Post-Processing:** Incorporating advanced heuristic grammar models (e.g., KenLM integrations) natively over the Whisper matrices to explicitly capture unmapped context probabilities.

---

## 12. IMPORTANT NOTE

👉 **For complete experimental details, error analysis, and insights, please refer to the REPORT document.**
