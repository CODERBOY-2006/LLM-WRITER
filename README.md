# LLM-WRITER

A single-file Python tool that proofreads your text files with a local [Ollama](https://ollama.com) model or any OpenAI-compatible API. Point it at a file or a whole folder, watch the progress on each file, and choose where the corrected copies are saved.

You can also swap the built-in grammar prompt for your own (for example "rewrite in a formal tone" or "translate to Spanish") and save it for next time.

- **No dependencies.** Python 3.8+ and the standard library only.
- **Safe by default.** Originals are never touched unless you ask. Results go to `name.fixed.ext` copies.
- **Local or hosted.** Ollama on your machine, or OpenAI, OpenRouter, Groq, LM Studio, vLLM and other OpenAI-compatible services.

The current version is `LLM Writer v3.py`. `LLM Writer.py` and `LLM Writer v2.py` are earlier versions.

**New in version 3:** paths with spaces work without quotes at the `grammar>` prompt, a file can be typed without its extension, and a full path that does not exist is reported as one clear message.

## Contents

- [Quick start](#quick-start)
- [Interactive mode](#interactive-mode)
- [One-off mode](#one-off-mode)
- [Providers](#providers)
- [Custom prompts](#custom-prompts)
- [Editing a whole folder](#editing-a-whole-folder)
- [Where results are saved](#where-results-are-saved)
- [Command reference](#command-reference)
- [How it works](#how-it-works)
- [Limitations](#limitations)

## Quick start

1. Install [Ollama](https://ollama.com) and make sure it is running.
2. Download a model:
   ```bash
   ollama pull llama3.2
   ```
3. Get the script and run it:
   ```bash
   python "LLM Writer v3.py"
   ```

The program asks which provider and model to use, then waits for a file path.

## Interactive mode

Run the program with no paths and it keeps running until you close it. It asks you, in order, for:

1. **Provider**: `ollama` (local) or `openai` (any OpenAI-compatible API).
2. **Model**: for Ollama it lists the models you have installed so you can pick by number or name.
3. **Prompt**: the built-in grammar fixer, one of your saved prompts, or a new one.

Then type a path. After the files are found it asks where to save the results.

```
$ python "LLM Writer v3.py"
Select a provider:
  1) ollama  (models running locally)
  2) openai  (OpenAI-compatible API)
Provider [ollama]: 1
Installed Ollama models:
  1) llama3.2:latest (2.0 GB)
  2) gemma3:4b (3.3 GB)
Choose a model by number or name [llama3.2:latest]: 2
Select a prompt:
  1) grammar  (built in) fix grammar, spelling and punctuation  <- current
  2) + write a new prompt
Choose a prompt [grammar]:
provider=ollama (http://localhost:11434) model=gemma3:4b prompt=grammar
grammar> notes.md
Where should the results be saved?
  1) next to the originals (name.fixed.ext)
  2) overwrite the originals (a .bak copy is kept)
  3) a different folder
Choose where to save [1]:
[1/1] notes.md  changed -> notes.fixed.md (4 chunks, 3 edited, 6.2s)
grammar> quit
```

Quit with `quit`, `exit`, Ctrl+C or Ctrl+D. Ctrl+C while a file is being processed cancels just that run and returns you to the prompt.

### Interactive commands

| Command | What it does |
| --- | --- |
| `<path> [<path> ...]` | Edit files or folders ([how to type paths](#typing-paths)) |
| `folder [PATH]` | Edit every file in a folder, with progress on each ([details](#editing-a-whole-folder)) |
| `prompt` | Choose, write, save or delete a prompt |
| `prompt NAME` | Switch to a saved prompt |
| `prompt show` | Show the prompt in use |
| `prompts` | List saved prompts |
| `provider` | Choose `ollama` or `openai` again |
| `models` (or `model`) | Pick a model; lists installed models for Ollama |
| `model NAME` | Switch to a model by name |
| `output` | Choose where results are saved |
| `output PATH` | Save results in that folder |
| `diff` | Toggle showing what changed |
| `inplace` | Toggle overwriting originals |
| `dryrun` | Toggle writing nothing |
| `recursive` | Toggle including subfolders |
| `settings` | Show the current settings |
| `help` | Show the command list |
| `quit` | Exit |

### Typing paths

At the `grammar>` prompt you can paste a single path as it is, even if it contains spaces:

```
grammar> C:\Users\you\Desktop\RAW DATASETS\folder_00000\My Article.txt
```

- **Quotes** are optional for one path. When you type several on one line, quote any that contain spaces: `"first draft.txt" "second draft.txt"`.
- **Missing extension:** Windows often hides extensions such as `.txt`. If you include the folder and leave the extension off (`C:\docs\My Article`), the file is found as long as only one file in that folder has that name. This does not work for a bare file name, or when typing several paths.
- **Not found:** if a full path does not exist, you see `not found:` followed by the whole line. Check the spelling and the extension.

## One-off mode

Give it paths and it processes them and exits, which is handy for scripts.

```bash
python "LLM Writer v3.py" essay.txt                       # writes essay.fixed.txt
python "LLM Writer v3.py" docs/ --recursive --diff        # every .txt and .md under docs/
python "LLM Writer v3.py" notes.md --in-place             # overwrite, keeping notes.md.bak
python "LLM Writer v3.py" notes.md --dry-run --diff       # preview only, write nothing
python "LLM Writer v3.py" docs/ -r --output-dir fixed/    # copies go to fixed/, structure kept
python "LLM Writer v3.py" notes.md --model gemma3         # pick the Ollama model
python "LLM Writer v3.py" notes.md --prompt formal        # use a saved prompt
```

In a terminal, always put quotes around a path that contains spaces, and type the full file name including its extension. The easier path typing above applies only to the `grammar>` prompt.

Add `-I` / `--interactive` to stay running after the given paths are processed.

When you give a folder as a path, here or at the `grammar>` prompt, it is scanned for `.txt` and `.md` files. Change that with `--ext`, for example `--ext .txt,.md,.rst`. To edit every file in a folder, use the [`folder` command](#editing-a-whole-folder).

Exit codes: `0` success, `1` at least one file failed, `2` invalid arguments, `130` cancelled.

## Providers

### Ollama (default)

Uses the local [`/api/chat`](https://docs.ollama.com/api/chat) endpoint and lists installed models with `/api/tags`.

```bash
python "LLM Writer v3.py" essay.txt --model llama3.2
python "LLM Writer v3.py" essay.txt --host http://192.168.1.20:11434   # Ollama on another machine
```

If `--model` is not given in one-off mode, `llama3.2` is used.

### OpenAI-compatible APIs

Use `--provider openai` with a model name. Set your key in an environment variable rather than on the command line, where it would show up in your process list.

```bash
export GRAMMAR_API_KEY=sk-...        # OPENAI_API_KEY also works
python "LLM Writer v3.py" essay.txt --provider openai --model gpt-4o-mini
```

Other services work by changing the base URL:

| Service | `--api-url` |
| --- | --- |
| OpenAI (default) | `https://api.openai.com/v1` |
| OpenRouter | `https://openrouter.ai/api/v1` |
| Groq | `https://api.groq.com/openai/v1` |
| LM Studio (local) | `http://localhost:1234/v1` |

```bash
python "LLM Writer v3.py" essay.txt -p openai -m YOUR_MODEL_NAME \
    --api-url https://api.groq.com/openai/v1
```

Some models reject `temperature: 0`. The program notices and retries without it.

> **Privacy:** with the `openai` provider, the text of your files is sent to the API you configure. The program prints a note with the URL each time. Use Ollama if your files must stay on your machine.

## Custom prompts

The built-in prompt fixes grammar, spelling and punctuation and nothing else. To do something different, write your own instruction.

In interactive mode, choose **write a new prompt** in the prompt menu (or type `prompt`):

```
prompt> Rewrite this in a formal tone without changing the meaning.
      >
Save as (a name, or Enter to use it without saving): formal
  saved as 'formal' in /home/you/.grammar_fixer/prompts.json
```

Finish the text with an empty line. Saved prompts show up in the menu next time, and you can switch with `prompt formal`, delete them from the menu, or use one in a one-off run with `--prompt formal`.

Prompts are stored as JSON in `~/.grammar_fixer/prompts.json`. Use `--prompts-file FILE` to keep them somewhere else, such as a shared folder.

Things to know:

- Your prompt runs on each piece of the file (about 2,000 characters) separately. That suits tone changes, translation and clean-up. An instruction like "add a title at the top" would be applied to every piece. Raise `--chunk-size` if you need longer pieces.
- The built-in grammar prompt rejects replies that differ much in length from the original. Custom prompts skip that check, because a summary or translation can legitimately change the length.
- The text inside your files is treated as material to edit, never as instructions to the model.

## Editing a whole folder

Use `folder` in interactive mode to edit every file in a folder with the current prompt and see progress on each one.

```
grammar> folder my-docs
Include subfolders? [y/N]: y
Where should the results be saved?
  ...
6 files in /home/you/my-docs (subfolders included)
Prompt: formal   Model: ollama/gemma3:4b (http://localhost:11434)
Output: new files in /home/you/fixed (folder structure kept)
Continue? [Y/n]:
[1/6] a.txt  [#####-----] 50%  chunk 2/4          <- updates live
[1/6] a.txt  changed -> a.txt (4 chunks, 3 edited, 6.2s)
[2/6] bin.dat  skipped (binary file)
...
Finished 6/6 files in 31.4s: 4 changed, 1 unchanged, 1 skipped, 0 failed
Results saved in /home/you/fixed
```

- **Live progress:** on a terminal each file shows a progress bar that updates per chunk, then a final line with the result and time. When output is piped, only the final line per file is printed.
- **Which files:** every file in the folder, whatever its extension. It skips hidden files and folders, `.bak` files, earlier `.fixed` outputs, binary files, files that are not UTF-8 text and files over 5 MB.
- **Confirmation:** it always shows what will happen and asks before starting. Overwriting originals defaults to No.
- **Failures:** if three files in a row fail because the server cannot be reached, it stops instead of working through the rest. Ctrl+C cancels and prints a summary of what finished.

## Where results are saved

After you pick files, interactive mode asks where to save. Your choice is remembered for the session, so pressing Enter repeats it.

1. **Next to the originals** (default): `essay.txt` becomes `essay.fixed.txt`.
2. **Overwrite the originals**: a `.bak` copy of each file is kept, and you are asked to confirm.
3. **A different folder**: created if needed. When the files came from a folder, its subfolder structure is kept. Two files with the same name from different places become `a.txt` and `a-2.txt`, so nothing is lost.

Change it any time with `output`, `output PATH` or `inplace`. In one-off mode use `--in-place` or `--output-dir DIR` (they cannot be combined). A dry run writes nothing and skips the question.

If you choose a file's own folder as the destination, the program saves a `.fixed` copy instead, so an original is never overwritten by accident.

## Command reference

```
python "LLM Writer v3.py" [options] [paths ...]
```

| Option | Description |
| --- | --- |
| `paths` | Files or folders to edit. With none, the program runs interactively |
| `-p`, `--provider {ollama,openai}` | Where the model runs (default: ollama) |
| `-m`, `--model MODEL` | Model name (default for Ollama: `llama3.2`; required for `openai` in one-off mode) |
| `--prompt NAME` | Use a saved prompt instead of the grammar fixer |
| `--prompts-file FILE` | Where prompts are saved (default: `~/.grammar_fixer/prompts.json`) |
| `--host HOST` | Ollama server (default: `http://localhost:11434`) |
| `--api-url URL` | Base URL of the OpenAI-compatible API (default: `https://api.openai.com/v1`) |
| `--api-key KEY` | API key. Prefer the `GRAMMAR_API_KEY` or `OPENAI_API_KEY` environment variable |
| `-I`, `--interactive` | Keep running after the given paths are processed |
| `--ext EXT` | Extensions to pick up in folders (default: `.txt,.md`) |
| `-r`, `--recursive` | Include subfolders |
| `-i`, `--in-place` | Overwrite originals, keeping a `.bak` copy |
| `-o`, `--output-dir DIR` | Save results in this folder, keeping folder structure |
| `-d`, `--diff` | Show what changed |
| `-n`, `--dry-run` | Do not write any files |
| `--chunk-size N` | Characters sent per request (default: 2000) |
| `--timeout SECONDS` | Seconds to wait per request (default: 300) |

Options you leave out in interactive mode are asked for when the program starts. For example, `--provider ollama` skips the provider question and goes straight to the model list.

## How it works

1. The file is read as UTF-8 and split into chunks at paragraph breaks (long paragraphs at sentence ends).
2. Each chunk is sent to the model with temperature 0 and an instruction to edit only that chunk.
3. The replies are put back together in order.

Along the way it:

- keeps Windows (`\r\n`) line endings and a UTF-8 byte order mark if the file had them;
- skips fenced code blocks in `.md` files, so code is never "corrected";
- strips `<think>...</think>` blocks that reasoning models sometimes add;
- keeps the original text for any chunk where the reply is empty, cut off, or (for the grammar prompt) very different in length, and prints a warning.

## Limitations

- Only UTF-8 text files are supported. Word documents and PDFs are not read.
- Small local models sometimes reword sentences even when told not to. Try `--diff` or `--dry-run` on a few files first, and use a larger model if the changes are too eager.
- Quality and speed depend entirely on the model you choose.
- Chunks are edited independently, so the model does not see the rest of the document.