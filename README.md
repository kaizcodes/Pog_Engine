# Pog Engine

**Pog Engine** is an AI-powered pipeline for analyzing virality in OBS or stream VODs. It transcribes your content, finds potential viral moments using **LLMs, speech emotion recognition, and audio analysis**, then exports ranked highlights as **DaVinci Resolve timeline markers**.

Finish your stream, run Pog Engine, and get your best moments without scrubbing through hours of footage.

**Fully offline by default.** The optional [hosted API mode](#using-a-hosted-api-instead-of-ollama-optional) and [hosted judge](#using-jev-or-nace-as-the-judge-optional) send transcript text and generated titles to the provider you pick, never audio or video.

Built by solo content creator, for solo content creators & editors.

> **Note:** Pog Engine currently cannot detect purely visual moments like physical comedy or crazy gameplay.



## PC Requirement

- NVIDIA GPU (8GB+ VRAM, 10GB recommended)
- CUDA 12.4 compatible
- Ollama capable of running:
  - `qwen3.5:9b-q4_K_M` (6.6GB, should fit on 8gb cards with headroom for context)
  - Smaller models like 4b also work but their quality will need to be tested (I don't have time)

Built around an RTX 3080 (10GB VRAM). If you have more VRAM you can try using larger and smarter models.

**IF YOU ARE USING AMD GPU**:
- 8GB+ VRAM, 10GB recommended
- **ROCm compatible, [list of cards that has ROCm support](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html)**
- You will be very slow during step 1 and 2 because they will be running on CPU, I can't find a workaround.
- AMD SUPPORT WILL BE LIMITED BECAUSE I DON'T OWN AN AMD GPU.

## OBS Setup Requirement FOR LOCAL RECORDED VOD

**If you are using VODs downloaded from a streaming platform, you can skip this step.**

Pog Engine was written to work best with a locally recorded VOD with separated audio channels.

Your OBS recording **must match the required configuration exactly**:

> <img width="1920" height="1404" alt="pog" src="https://github.com/user-attachments/assets/78af85a5-0b44-4fd7-8151-d6033ab1d802" />


## 1. Installing Ollama:

Install [Ollama](https://ollama.com/download/windows)

After finish installing Ollama, LOGIN NOT REQUIRED.

Open Command Prompt and type: ```ollama run qwen3.5:9b-q4_K_M```

This downloads qwen3.5:9b-q4_K_M, and Ollama automatically picks up the model. 

## 2. Setting up Pog_Engine
Get PogEngine.zip here
https://github.com/kaizcodes/Pog_Engine/releases/tag/Release

1. Extract ZIP and store the files in ```Pog_Engine``` folder
2. Run **Install_PogEngine.bat**
3. Click browse and select ```Pog_Engine``` folder
4. Then **Start Setup**

Your final result should say OK / Already Downloaded

<img width="845" height="703" alt="{7B6681C9-FB82-46E4-A084-B8C94ABC8A03}" src="https://github.com/user-attachments/assets/f203b77d-9957-4266-9eb5-c77d891d2565" />


*Side note: You can put whatever you want in gallery, I added this so I could use my fanart as screensaver while waiting for it to finish.

## How to use:

1. Place **Drag MP4 on me** shortcut in your **VOD folder**
3. Drop your VOD.mp4 onto the shortcut
4. Go to the created folder
5. Open **Run_Pog_Engine.bat**
6. Watch it works

Files you'll need for Davinci Resolve:

VOD.mp4

VOD_**fixed**.srt (must have fixed in name)

top50_highlights.edl (your highlight markers)

When the run is finished, the Run All window shows the VOD with a marker for every
highlight. Press **KEEP** on the ones you want and import **picked_markers.edl** to get
only those.


You are welcomed to use any marker conversion tool to convert Davinci Resolve markers to use in other programs.

## Known Issues:
Please report any issues to the [issues tab](https://github.com/kaizcodes/Pog_Engine/issues).

- Step 5 is unbearably slow.
> Open Task Manager and see if your **GPU** is 100% usage, if it says CPU then you need to reinstall Ollama, you don't need to redownload the LLM model, Ollama breaks every now and then for some reason.

## If you wish to support me
You can buy me a coffee here: https://ko-fi.com/kaizuchaneru
or check out my Twitch: https://www.twitch.tv/kaizuchaneru

The money will be put into development and maintaining this project and any spare change will be donated to local orphanages.

## ADVANCED USERS ##
## Configure Pog Engine
I made the default settings for Pog Engine to work on all machines, this configurator tool is more for advanced power users who want to tweak their parameters.

Launch **ConfigurePogEngine.bat**

You can change the presets model I have written to use on my own machine and I know will work on machines with similar spec.

You can adjust whisper parameters if you know the parameters works for you specifically.

## Using a hosted API instead of Ollama (optional)

This is for you if you don't have a GPU that can handle the LLM stages, or you just want to use your subscription or use a SMARTER model. You don't need to install Ollama.

Transcription and emotion scoring still run on your PC. Only the LLM stages use the API.

1. Get an API key from your provider and set a spending limit there
2. Launch **ConfigurePogEngine.bat**
3. In the **LLM backend** box, choose `api`. The address and key rows appear
4. Pick or type the address, paste your key and click **Save key**
5. The model boxes unlock. Type the model you want, or keep the suggested one
6. Click **Test**. It sends each model one tiny question, so you know the key and model work before a long run
7. Click **Save to pipeline_config.py**

Example values:

| Provider | Address | Model |
|---|---|---|
| OpenAI | `https://api.openai.com/v1` | `gpt-6-luna` |
| Claude | `https://api.anthropic.com/v1` | `claude-haiku-5-5` |
| OpenRouter | `https://openrouter.ai/api/v1` | `openai/gpt-6-luna` |

You can set a `POG_API_KEY` environment variable instead of saving the key. If you have both, `POG_API_KEY` is used.

**Cost:** about $0.10 or less for a 5-hour VOD on `gpt-6-luna` at December 2026 prices. Other models can cost a lot more. Check the current prices, and set a spending limit with your provider.

To keep it low, Pog Engine:
- Sends each transcript part once at full price. The next passes reuse it at the provider's cached price, where the provider supports it.
- Saves finished replies in `step5_analyze_highlights/api_replies`. If you stop a run and start it again, you don't pay for them twice. Delete that folder to ask the model again.
- Can use OpenAI's **flex** tier, which is half price but slower. Turn on `API_FLEX` in the configurator for overnight runs.

Claude's address gives no cached price, and Claude bills its thinking as output. Anthropic calls this OpenAI-style address a way to try its models, not a long-term solution.

**Your key:** **Save key** stores it in Windows Credential Manager. Other programs running under your Windows account could read it.

**Your privacy:**
- Transcript text, generated titles and timestamps are sent to the provider. Audio and video are never sent.
- If your VOD has a single audio track, other people's voices can end up in the transcript, and that text is sent too.
- Data policies differ between providers. OpenAI states that API data is not used for training by default. Free tiers and some hosts may train on your text. Read your provider's policy first.

## Using a separate judge provider (optional)

Verification and judging can use a different hosted provider from the one that finds clips.

1. Launch **ConfigurePogEngine.bat**
2. In the **LLM backend** box, set **Judge provider** to `api`
3. Enter the judge provider address and model, paste its key, and click **Save key** next to the judge address
4. Click **Test** to send the judge one tiny question, then **Save to pipeline_config.py**

For an OpenRouter Decisions model such as Perplexity Decider, use `https://openrouter.ai/api/v1/decisions` as the judge address and `perplexity/pplx-decider-v1.3:free` as the model. Decisions endpoints do not use chat completions: verification asks for a calibrated probability and judging asks for a 1-10 score.

You can set `POG_JUDGE_API_KEY` instead of saving the judge key. Only verification and judging use this provider; discovery and audio-scan titling stay on the main LLM backend.

## Using Jev or Nace as the judge (optional)

[TypeSafe Jev](https://docs.typesafe.ai/) and [Nace Drex](https://console.nace.ai/docs/drex/quickstart) are small hosted models that answer yes/no questions. They can check and rank your clips in seconds, but they can't find clips, so Ollama or a hosted API still does that part.

1. Launch **ConfigurePogEngine.bat**
2. In the **LLM backend** box, set **Judge** to `jev` or `nace`
3. Paste your key and click **Save key**. The judge model unlocks, already set to the newest one. You can type another. Click **Test** to try it
4. For Nace, set the plan to `free` or `paid`. This keeps requests inside your account's rate limit
5. Click **Save to pipeline_config.py**

A VOD with 150 candidates needs 30 requests and about 65,000 input tokens. That is less than $0.01 on either service at December 2026 prices, and it fits in the free Nace plan without waiting.

Clip titles, reasons and the transcript text around each clip are sent to the service. You can set `TYPESAFE_API_KEY` or `NACE_API_KEY` instead of saving a key.

## Updating Pog Engine:

If you are on v.1, please remove everything inside of your current install of Pog Engine.

Run **Update_PogEngine.bat** in your Pog Engine folder. It checks the latest
GitHub release, and if yours is older it downloads the release ZIP and
replaces **only the code files that actually changed** (compared by hash).
Your models, VOD folders, gallery, and run histories are never touched, and
your ConfigurePogEngine tunings plus your machine's paths (whisper/model
folders) are carried into the new files automatically. Replaced originals are
kept in `update_backup_<release>_<date>/` so you can undo by copying them back.
Useful flags: `Update_PogEngine.bat --check-only` (just show versions),
`--ref v2.0.1` (update to a specific release), `--yes` (skip the confirm
prompt), `--force` (re-apply even when versions match).

An older updater does not know about `llm_api.py` or the files of the new Run All
window. If they are missing after you update, run `Update_PogEngine.bat --force`
once, then **Install_PogEngine.bat** > **Start Setup** to add `pywebview`. Until
then Run All opens its classic window. You can also pick the classic window in
**ConfigurePogEngine.bat** (**Run All window**).

## Companion tools (COMING SOON): 
These are scripts that I wrote to speed up your editing process, you can buy the full pack here:

1-Click Import 
>Import needed files and create a a folder with your VOD.mp4, VOD.srt (transcription), highlights_markers.edl, and automatically populate a timeline with needed items (transcription need to be imported manually)

Send Markers from Timeline to Clip
>Send marker from timeline to clip so when you move the clip to another timeline to edit, the marker follows.

Marker Tracker
>Instead of using Index, you can move this window around to view your markers in order and categories

Subtitle to Marker 
>Turn keywords in transcription into markers to find words you say a lot during hype moments like "nice!", this feature is already included in Pog Engine, this script is here just in case the AI misjudged your hype moment so you can manually find these moments yourself.


## Tech Stack

- Python 3.12
- Ollama
- Whisper.cpp
- FFmpeg
- PyTorch
- DaVinci Resolve

## Special Thanks to Gootecks the inspiration behind the project:

<img width="656" height="180" alt="image" src="https://github.com/user-attachments/assets/0e03bcc3-31a0-4f13-be90-3da26305eeac" />

I met him at an event before COVID, genuinely a cool guy, literally made PogChamp.

## Pog Engine history:

I remember hearing that 99% of streamers quit because they can't put out content on other platforms to grow their audience so they get stuck streaming to 1 viewer and burn out. I, myself, fell into this trap multiple times. Laziness or the unwillingness to watch over 5-6 hours of my own VOD is just too time consuming, even at 2x speed. It's just impossible to grow unless you have a lot of free time or spend money on someone who can scrub the VOD and edit it for you. So I built tools that help me cut down time spent scrubbing.

Pog Engine started as a caption finder, I used another tool to transcribe my content then a script would look through the transcription to find where I say things like "clip that" or "that's crazy" and it would mark it down for me in Davinci Resolve. This script is still available as "Subtitle to Marker".

Online AI models were too expensive and a 5 hour transcript would eat up all the quota before it can even give you something useful. Then local AI models became free and usable on consumer machines. I had the idea to point AIs to read my transcription to find if what I said during the stream could go viral. After a year of sleepless nights, dogfooding, trials and errors until I've finally arrived at Pog Engine today.
