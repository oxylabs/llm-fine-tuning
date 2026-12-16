# LLM Fine-Tuning
[![Oxylabs LLM fine-tuning](https://raw.githubusercontent.com/oxylabs/product-integrations/refs/heads/master/banners/155-LLM-Fine-Tuning.png)](https://oxylabs.io/products/web-api/scrape?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&utm_campaign=banner&groupid=877)

<a href="https://oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&utm_campaign=banner&groupid=877"><img src="https://img.shields.io/badge/🚀_Get_Started-FF6B35?style=for-the-badge" alt="Get started"></a>
<a href="https://developers.oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&utm_campaign=banner&groupid=877"><img src="https://img.shields.io/badge/📚_Documentation-4A90E2?style=for-the-badge" alt="Documentation"></a>
<a href="https://dashboard.oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&utm_campaign=banner&groupid=877"><img src="https://img.shields.io/badge/📊_Dashboard-2EA44F?style=for-the-badge" alt="Dashboard"></a>
<a href="https://discord.gg/Pds3gBmKMH"><img src="https://img.shields.io/badge/💬_Discord-5865F2?style=for-the-badge" alt="Discord"></a>
<a href="https://www.youtube.com/@oxylabs"><img src="https://img.shields.io/badge/▶️_YouTube-FF0000?style=for-the-badge" alt="YouTube"></a>

## LLM Fine-Tuning: Amazon Product Title Generator

This repository is a hands-on example of LLM fine-tuning applied to e-commerce data. It uses an Amazon scraper to collect ~10,000 real product listings, cleans the resulting dataset, and fine-tunes `Qwen3-1.7B-Base` — an open base LLM — so it learns to write Amazon-style product titles. It's built as a developer resource for anyone researching how fine-tuning an LLM works in practice, from raw scraped data to a trained model.

The workflow follows one pipeline end to end: **Amazon scraper → clean → fine-tune LLM → test**. Everything below is covered in the order it happens in that pipeline, plus two explainer sections at the end for context.

- [What is LLM fine-tuning?](#what-is-llm-fine-tuning)
- [Key features](#key-features)
- [What's in here](#whats-in-here)
  - [Requirements](#requirements)
  - [Setup](#setup)
- [Fine-tuning an LLM vs. prompting an LLM or AI scraper](#fine-tuning-an-llm-vs-prompting-an-llm-or-ai-scraper)
- [Practical use cases](#practical-use-cases)
- [Related Oxylabs AI agent tooling](#related-oxylabs-ai-agent-tooling)
- [Why choose Oxylabs?](#why-choose-oxylabs)
- [FAQ](#faq)
- [Learn more](#learn-more)
- [Contacts](#contacts)

## What is LLM fine-tuning?

LLM fine-tuning is the process of taking a pre-trained base model and continuing its training on a narrower, task-specific dataset, so its outputs adapt to that task instead of relying only on general knowledge from pretraining.

In this repository, fine-tuning the LLM means:

- Starting from `Qwen3-1.7B-Base`, an open base model.
- Training it with LoRA (Low-Rank Adaptation), which updates a small set of additional weights instead of the full model. This is why the training step in this repo fits on Kaggle's free 2× T4 GPU tier instead of requiring large-scale computation.
- Using ~10,000 scraped and cleaned Amazon product listings as the training data, so the model learns the pattern of turning product attributes into an Amazon-style title.
- Running for a small number of epochs (three, in the reference run) while watching `eval_loss` to know when the model has learned the pattern versus when it's starting to overfit.

The result is a small, specialized model rather than a general-purpose one: it's trained specifically to write product titles in the style found in the training data, not to hold a general conversation.

## Key features

- **Amazon scraper** — single-request scripts for a best-sellers page or a single product, plus a full scraper that collects ~10,000 products in about 5 minutes via the Oxylabs Web Scraper API.
- **Resumable scraping** — the scraper can be stopped at any time and picks up where it left off when run again.
- **Category collection** — a browser console script that walks Amazon's best-sellers categories and writes `categories.json`; a ready-made version (15 root categories, 194 sub-categories) is included.
- **Dataset cleaning** — a cleaning script that removes repeated spec values, repeated runs of 30+ words, and duplicate rows, and reports what it removed.
- **LoRA fine-tuning script** — trains `Qwen3-1.7B-Base` on the cleaned dataset, designed for Kaggle's free GPU tier, with a documented path for running on smaller local hardware.
- **Evaluation tooling** — test scripts that run the fine-tuned model against held-out products and score each generated title by how many of its words actually appear in the source text, to catch invented content.

## What's in here

| Path | What it is |
| --- | --- |
| `scraper/single-request/` | One API call each: a best sellers page, a product page |
| `scraper/get-categories/` | Browser script that collects category IDs into `categories.json` |
| `scraper/scraper.py` | Scrapes 10,000 products into `dataset.jsonl` |
| `scraper/clean-dataset.py` | Removes repeated text, writes `dataset.clean.jsonl` |
| `trainer/train.py` | LoRA fine-tuning script |
| `trainer/dataset.clean.jsonl` | Example of the cleaned dataset (150 lines only) |
| `testing/` | Test scripts, held-out products, and the results from the video |

## Requirements

- Python 3.10+
- Oxylabs Web Scraper API credentials
- A GPU for training. Free option: Kaggle with 2× T4.

## Setup

```bash
git clone <this-repo>
cd fine-tune-llm
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

For scraping:

```bash
pip install requests python-dotenv
```

For training and testing:

```bash
pip install transformers datasets peft torch
```

Or everything at once: `pip install -r requirements.txt`

Add your credentials to `scraper/.env`:

```
OXYLABS_USERNAME="your_username"
OXYLABS_PASSWORD="your_password"
```

> [!TIP]
> **No credentials yet?** Create an account at [dashboard.oxylabs.io](https://dashboard.oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&groupid=877). To evaluate our products before purchasing, you may request a free trial by submitting an inquiry. Free trials are subject to approval and involve no upfront commitment.

### Step 1 — Try a single Amazon scraper request

```bash
cd scraper/single-request
python best-sellers.py     # category page  → best-sellers.json
python product.py          # one ASIN       → product.json
```

Change `query` in either file to use a different category or ASIN. `parse: True` returns clean JSON instead of raw HTML.

### Step 2 — Get the category IDs

`scraper/get-categories/categories.json` is ready to use: 15 root categories, 194 sub-categories. It's a cleaned up version, and doesn't include all categories.

To collect your own:

1. Open [amazon.com/gp/bestsellers](https://www.amazon.com/gp/bestsellers).
2. Open Chrome DevTools → Console.
3. Paste in `category-scraper.js` and press Enter.
4. It downloads `categories.json`. Raise `MAX_DEPTH` to walk deeper.

### Step 3 — Scrape the Amazon dataset

```bash
cd scraper
cp get-categories/categories.json .
python scraper.py
```

Writes `dataset.jsonl`. Around 10,000 products in about 5 minutes.

> [!WARNING]
> Request volume depends on your subscription plan.

Stop the script anytime. Run it again and it continues where it left off.

Settings at the top of the file: `TARGET_PRODUCTS`, `PAGES_PER_CATEGORY`, `DOMAIN`, `GEO_LOCATION`.

### Step 4 — Clean the dataset

```bash
python clean-dataset.py
```

Reads `dataset.jsonl`, writes `dataset.clean.jsonl`, and prints what it removed: repeated spec values, repeated runs of 30+ words, duplicate rows.

Before training, hold a few categories out of the dataset for testing. You can use `testing/data-for-testing.jsonl`.

### Step 5 — Fine-tune the LLM

On Kaggle, as in the video:

1. Create a notebook and upload `dataset.clean.jsonl` as a private dataset.
2. First cell: `!pip uninstall -y torchao`
3. Second cell: paste `trainer/train.py` and set the two paths:

```python
DATA_PATH = "/kaggle/input/<your-dataset>/dataset.clean.jsonl"
OUTPUT_DIR = "/kaggle/working/Amazon-title-gen"
```

4. Settings → Accelerator → **GPU T4 x2**. Turn **Internet on**.
5. Save Version → Save & Run All (Commit).
6. Follow the Logs tab. Three epochs took about 5.5 hours.
7. Download the output folder when the run finishes.

Locally:

```bash
cd trainer
python train.py
```

On a small machine, switch `MODEL_NAME` to `Qwen/Qwen3-0.6B-Base` or similar and lower `MAX_LENGTH`. The base model downloads on first run.

Reading the logs:

- `eval_loss` falling → keep training.
- Flat over several checks → training is done.
- Rising, while training loss keeps falling → overfitting.
- `load_best_model_at_end` restores the best checkpoint, not the last one.

### Step 6 — Test the fine-tuned model

Put the trained `Amazon-title-gen` folder inside `testing/`, or point `MODEL_DIR` at `../Amazon-title-gen/final`.

```bash
cd testing
python test-model-single.py    # one product
python test-model.py           # all held-out products → test-results.json
```

`test-model.py` prints the generated title, the real title, and a word-match count: how many words in the generated title appear in the source text. A low count means the model invented something.

> [!IMPORTANT]
> The prompt must end with a newline (`\n`). That is the format the model was trained on.

## Fine-tuning an LLM vs. prompting an LLM or AI scraper

AI-powered scraping and title generation can mean a few different things in practice. This section lays out where fine-tuning an LLM — the approach used in this repo — sits relative to two other common patterns: prompting a general-purpose LLM at inference time, and AI scrapers that use an LLM to interpret pages during scraping.

| Criteria | Fine-tuning an LLM | Prompting a general-purpose LLM | AI Scraper (LLM-based extraction) |
| --- | --- | --- | --- |
| **Adaptation** | Model weights, via LoRA training | Nothing in the model — only the prompt, per call | Nothing in the model — an LLM parses each page as it's scraped |
| **Processing stage** | Once, during training | At inference time, every time a title is generated | During data collection, while parsing the page |
| **Purpose of data** | Training data for fine-tuning | Optional context passed into a prompt | The content being extracted or interpreted |
| **Format source** | Learned into the model from training examples | Through prompt instructions each call | Through the extraction prompt/schema each call |
| **Ideal use** | A repeatable, narrow task, like generating titles in one consistent style | Ad hoc or varied tasks that don't justify training a model | Turning unstructured pages into structured data |

In short: this is a fine-tuning pipeline that uses a scraper for its dataset, rather than a scraper that uses an LLM for extraction.

## Practical use cases


| Use case | What this pipeline gives you |
| --- | --- |
| Standardizing product titles across a catalog | A fine-tuned model that generates consistent, Amazon-style titles from structured attributes |
| Learning the fine-tuning workflow end to end | Scraping, cleaning, LoRA fine-tuning and evaluation connected in one runnable example |
| Turning scraped category data into a text generator | The same scrape, clean and fine-tune pattern, pointed at a different target field |
| Comparing a fine-tuned model against prompting | Test scripts and word-match scoring, to benchmark `Qwen3-1.7B-Base` against a general-purpose LLM |
| Running on modest hardware | A pipeline small enough for free-tier GPUs, so the whole loop can be rehearsed cheaply |
| Building a domain dataset | A cleaned, structured corpus from public listings, reusable beyond this one task |

## Related Oxylabs AI agent tooling

This LLM fine-tuning pipeline pairs an Amazon scraper with a trained model. If you are looking to connect Oxylabs products to AI coding assistants or AI agents more broadly, rather than fine-tuning a model yourself, these related repositories are built for that:

* [Oxylabs Agent Skills](https://github.com/oxylabs/agent-skills) – ready-made `skills.md` instructions that teach AI coding agents how to configure and call Oxylabs products, including the Web Scraper API, without guessing parameters.
* [Oxylabs MCP](https://github.com/oxylabs/oxylabs-mcp) – an MCP server that exposes Oxylabs [Web Scraper API](https://oxylabs.io/products/web-api/scrape?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&groupid=877) and [AI Studio](https://aistudio.oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&groupid=877) tools (including Amazon-specific scrapers) so AI models and agents can call them directly.

## Why choose Oxylabs?

- **Access handled for you:** JavaScript rendering, proxy rotation and traffic challenges are the service's problem, not your code's.
- **Built for scale:** the same infrastructure behind millions of daily requests, with a 195+ country proxy pool underneath.
- **Output you can use:** Markdown, HTML, structured JSON or a screenshot, chosen per request.
- **Pay for results, not attempts:** you are charged for successfully delivered results — see [pricing](https://oxylabs.io/products/web-api/scrape/pricing?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&groupid=877).
- **Support around the clock:** 24/7 support, trusted by 15,000+ clients globally.

## FAQ

### What is LLM fine-tuning?

Continuing training on a base model with your own examples, so it learns the shape of one task instead of being instructed about it in every prompt. Here that task is writing Amazon-style product titles from structured attributes.

### Fine-tuning or prompting — which should I use?

Prompt first. Fine-tuning earns its place when the task is narrow, repeated at volume, and the output format matters more than general reasoning. The [comparison section](#fine-tuning-an-llm-vs-prompting-an-llm-or-ai-scraper) above sets out the trade.

### How much data does this need?

This pipeline fine-tunes on roughly 10,000 cleaned Amazon listings. Fewer examples still teach a format; more help the model generalise across categories.

### What hardware is required?

LoRA on a 1.7B base model fits comfortably on a free-tier Kaggle or Colab GPU, which is why `Qwen3-1.7B-Base` was chosen. The full loop can be rehearsed without paid hardware.

### Where does the training data come from?

From public Amazon listings collected through the API in steps 1 to 3, then cleaned in step 4. You need Oxylabs credentials from the [Dashboard](https://dashboard.oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&groupid=877) to run those steps.

## Learn more

- [Web Scraper API documentation](https://developers.oxylabs.io/products/web-scraper-api?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&groupid=877) — full reference for the parameters used by the Amazon scraper in this repository.
- [Oxylabs dashboard](https://dashboard.oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&groupid=877) — create an account and get Web Scraper API credentials.
- [Qwen3-1.7B-Base model card](https://huggingface.co/Qwen/Qwen3-1.7B-Base) — details on the base model fine-tuned in this repo.
- [PEFT / LoRA documentation](https://huggingface.co/docs/peft/index) — background on the LoRA method used for fine-tuning.
- [Kaggle notebooks documentation](https://www.kaggle.com/docs/notebooks) — for running the fine-tuning step on free GPUs.

## Contacts

If you have questions or need support, reach out at [support@oxylabs.io](mailto:support@oxylabs.io), through live chat on the [Oxylabs Dashboard](https://dashboard.oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=llm-fine-tuning&groupid=877), or join our [Discord community](https://discord.gg/Pds3gBmKMH). You can also watch on [YouTube](https://www.youtube.com/@oxylabs) and follow Oxylabs on [GitHub](https://github.com/oxylabs). For enterprise inquiries, contact your dedicated account manager.
