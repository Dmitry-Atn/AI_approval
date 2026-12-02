# Medical approval CLI

Assess a prior authorization request and its supporting PDFs, extract the requested
patient/request and clinical details, and return an explained `APPROVE` or
`MANUAL_REVIEW` recommendation. The supplied case's actual output is
[examples/provided_case.output.json](examples/provided_case.output.json). 

## Install and run

Run commands from the project directory. Choose Docker, or install Python 3.14
locally using the instructions for your operating system.

### Docker

#### Check Docker and available contexts

```bash
docker version
docker context ls
```

#### Build the image

```bash
docker build -t ai-approval .
```

#### Show CLI help without an API call

```bash
docker run --rm ai-approval --help
```

#### Linux/macOS: assess the supplied PDFs and save output/result.json (OpenAI API call)

```bash
mkdir -p output
export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="gpt-4.1"
docker run --rm --user "$(id -u):$(id -g)" \
  --env OPENAI_API_KEY --env OPENAI_MODEL \
  --mount "type=bind,source=$(pwd),target=/input,readonly" \
  --mount "type=bind,source=$(pwd)/output,target=/output" \
  ai-approval --output /output/result.json --log-level DEBUG \
  /input/01_Prior_Auth_Request_Form.pdf \
  /input/02_Clinical_Notes_H_and_P.pdf \
  /input/03_CT_Chest_Report.pdf \
  /input/04_Laboratory_Results.pdf \
  /input/05_Pulmonary_Function_Tests.pdf
```

#### Windows PowerShell: assess the supplied PDFs and save output/result.json (OpenAI API call)

```powershell
New-Item -ItemType Directory -Force output | Out-Null
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_MODEL = "gpt-4.1"
docker run --rm `
  --env OPENAI_API_KEY --env OPENAI_MODEL `
  --mount "type=bind,source=$($PWD.Path),target=/input,readonly" `
  --mount "type=bind,source=$($PWD.Path)\output,target=/output" `
  ai-approval --output /output/result.json --log-level DEBUG `
  /input/01_Prior_Auth_Request_Form.pdf `
  /input/02_Clinical_Notes_H_and_P.pdf `
  /input/03_CT_Chest_Report.pdf `
  /input/04_Laboratory_Results.pdf `
  /input/05_Pulmonary_Function_Tests.pdf
```

### Windows (PowerShell)

Install Python 3.14 with the `py` launcher. These commands call the environment's
Python directly, so activation and PowerShell execution-policy changes are unnecessary.
If `py` is unavailable but Python 3.14 is on PATH, use `python` for the first command.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
$env:OPENAI_API_KEY = "your-api-key"
$env:OPENAI_MODEL = "gpt-4.1"

.\.venv\Scripts\python.exe -m ai_approval --output result.json --log-level DEBUG `
  01_Prior_Auth_Request_Form.pdf `
  02_Clinical_Notes_H_and_P.pdf `
  03_CT_Chest_Report.pdf `
  04_Laboratory_Results.pdf `
  05_Pulmonary_Function_Tests.pdf
```

### Linux/macOS (bash or zsh)

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="gpt-4.1"

python -m ai_approval --output result.json --log-level DEBUG \
  01_Prior_Auth_Request_Form.pdf \
  02_Clinical_Notes_H_and_P.pdf \
  03_CT_Chest_Report.pdf \
  04_Laboratory_Results.pdf \
  05_Pulmonary_Function_Tests.pdf
```

Both completed
recommendations exit `0`; operational failures exit `1`, preserve previous output
and print a safe diagnostic. Invalid arguments exit `2`. Output parent directories
must exist, and an input PDF cannot be overwritten.

`OPENAI_MODEL` defaults to `gpt-4.1`. Choose a model supporting structured Responses
outputs and `temperature=0`; temperature is fixed in code. The API key is needed
only for packets with one identifiable form. `.env.example` lists the settings;
`.env` **files are not loaded automatically**. Requests use the public OpenAI API with
`store=False`, a 60-second timeout and up to two SDK retries for transient errors.
There is no retry based on a clinical verdict.

## Processing flow

```mermaid
flowchart TD
    A[Read all PDF pages] --> B{Exactly one titled request form?}
    B -->|No| M[MANUAL_REVIEW]
    B -->|Yes| C[Parse and validate the form]
    C --> D[One OpenAI identity and clinical assessment]
    D --> E[Validate structured response and cited evidence]
    E --> F{All approval conditions satisfied?}
    F -->|Yes| P[APPROVE]
    F -->|No| M
    P --> J[Map to exact public schema]
    M --> J
    J --> O[Write report JSON]
```

Start in `ai_approval/cli.py`: `read_packet` → `assess_packet` → `decide` →
`CaseReport.to_report` → output.
`reader.py` reads PDFs, `parser.py` handles the structured form, `assessment.py`
owns the OpenAI request and validates its response, and `decision.py` builds the
report from that validated assessment. `models.py` defines the data contracts;
`evidence.py` checks MRNs and measurements; `observability.py` configures safe logs.


## Tests

On Linux/macOS with the environment activated:

```bash
python -m pytest
ruff check ai_approval tests
ruff format --check ai_approval tests
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check ai_approval tests
.\.venv\Scripts\ruff.exe format --check ai_approval tests
```

The lock file includes all runtime and development dependencies. Alternatively,
install compatible versions with `python -m pip install -e '.[dev]'` (PowerShell:
`.\.venv\Scripts\python.exe -m pip install -e '.[dev]'`).

All seven live cases are skipped unless explicitly enabled with an exported key:

```bash
python -m pytest tests/live --run-live -vv
```

In PowerShell, use `.\.venv\Scripts\python.exe -m pytest tests/live --run-live -vv`.

Live tests transmit synthetic and supplied case data to OpenAI and incur charges.
The supplied-case test writes only to a temporary directory.
## Assumptions and limitations

1. Authorization form should have the same title asn in an example to be identified as a form.
2. All PDF docs should contain text to be parsed.
3. Coosen model gpt-4.1 will become unavailable starting January 2027, so it need to be replaced soon. It may require code changes.

## Possible improvements

In priority order, with more time:

1. **Scans and image attachments:** add OCR or image interpretation for scanned PDFs
   and standalone images, preserve page references, and flag unreadable or uncertain
   text for review.
2. **Extended prompt injection protection**: there is a basic prompt injection protection, since 
   the system recieves external documents, so we have to protect the decision making model from this type of attack.   
2. **Confidence as a criteria**: confidence for each approval should be measured and used as a critera.
2. **Manual reviewer assistance**: once the request returned manual review status, it should also provide
   links to evidences, so reviewer will be able to analyze them faster.   
2. **Broader evaluation:** repeat live checks across more document layouts, identity
   variations, missing evidence, conflicting findings and injected instructions.
   Check extraction accuracy as well as the final recommendation.

