from datasets import load_dataset
import pandas as pd
import warnings
import json 
from pathlib import Path
import ast
warnings.filterwarnings("ignore", message=".*promote_options.*")
warnings.filterwarnings("ignore", message=".*precompiled_charsmap.*")

TSV_FILE_PATH = "/root/autodl-tmp/prune_sd3/GCC3/Train_GCC-training_with_header.tsv"
TASK_PATH = "/root/autodl-tmp/prune_sd3/local_dataset/train/final_pure_cat_prompts.jsonl"
TASK_JSONL_PATH = "/root/autodl-tmp/prune_sd3/local_dataset/train/final_pure_cat_prompts.jsonl"
TASK_TSV_PATH = "/root/autodl-tmp/prune_sd3/local_dataset/train/final_pure_cat_prompts.tsv"
TASK_CAT_PATH = "/root/autodl-tmp/prune_sd3/local_dataset/labels.csv"
TASK_F_PATH = "/root/autodl-tmp/prune_sd3/GCC3/fruit.csv"



def _unwrap_prompt_like_value(prompt):
    if prompt is None:
        return None

    if isinstance(prompt, (tuple, list)):
        if not prompt:
            return None
        prompt = prompt[0]

    if not isinstance(prompt, str):
        prompt = str(prompt)

    text = " ".join(prompt.strip().split())
    if not text:
        return None
    # Handle stringified tuple/list like "('a prompt', True)" or "['a prompt', true]".
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        parsed = None

    if isinstance(parsed, (tuple, list)) and parsed:
        first = parsed[0]
        if isinstance(first, str):
            text = " ".join(first.strip().split())
        else:
            text = " ".join(str(first).strip().split())
    elif isinstance(parsed, str):
        text = " ".join(parsed.strip().split())

    return text or None

def _check_and_normalize_prompt1(prompt, max_words=30,min_words=10):
    """
    提取并规范化提示文本，自动处理原生元组/列表或字符串化的元组/列表，
    最终只保留第一个有效字符串元素，并截断单词数。
    """
    text = _unwrap_prompt_like_value(prompt)
    if text is None:
        return None

    # 单词数截断
    words = text.split()
    if len(words) > int(max_words):
        text = " ".join(words[: int(max_words)])
    if len(words) < int(min_words):
        return None
    return text

def _ensure_task_tsv_cache(jsonl_path=TASK_JSONL_PATH, tsv_path=TASK_TSV_PATH, force_rebuild=False):
    tsv_file = Path(tsv_path)
    if tsv_file.exists() and not force_rebuild:
        return str(tsv_file)

    prompts = []
    invalid_count = 0
    jsonl_file = Path(jsonl_path)
    if not jsonl_file.exists():
        raise FileNotFoundError(f"JSONL file does not exist: {jsonl_path}")

    with jsonl_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                raw_prompt = item.get("prompt")
            elif isinstance(item, (list, tuple)) and item:
                raw_prompt = item[0]
            else:
                raw_prompt = item

            prompt = _check_and_normalize_prompt1(raw_prompt)
            # print(prompt)
            # assert False
            if prompt is None:
                invalid_count += 1
                continue
            prompts.append(prompt)

    tsv_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"prompt": prompts}).to_csv(tsv_file, sep="\t", index=False, encoding="utf-8")
    print(f"Converted JSONL to TSV cache: {tsv_file}")
    print(f"Valid prompts: {len(prompts)}, invalid prompts skipped: {invalid_count}")
    return str(tsv_file)




def get_task_random_cat(num_samples, random_state=None):
    # 读取cat
    try:
        tsv_path = TASK_CAT_PATH
        df = pd.read_csv(tsv_path, sep=",", encoding="utf-8")
        print("导入猫")
        if "Prompt" not in df.columns:
            raise KeyError("Column 'prompt' not found in task TSV cache.")

        n = min(int(num_samples), len(df))
        if n <= 0:
            return []

        prompts = df["Prompt"].sample(n=n, random_state=random_state).tolist()
        print(f"Successfully read task TSV cache: {tsv_path}")
        print(f"Randomly extracted {len(prompts)} prompts")
        return prompts

    except FileNotFoundError as e:
        print(f"Error: {str(e)}")
        return []
    except Exception as e:
        print(f"Error occurred while reading task prompts: {str(e)}")
        return []

def get_task_random_fruit(num_samples, random_state=None):
    # 读取fruit的prompt
    try:
        tsv_path = TASK_F_PATH
        sep = "," 
        df = pd.read_csv(tsv_path, sep=sep, engine="python", encoding="utf-8")
        if "prompt" not in df.columns:
            
            raise KeyError("Column 'prompt' not found in task TSV cache.")

        n = min(int(num_samples), len(df))
        if n <= 0:
            return []

        prompts = df["prompt"].sample(n=n, random_state=random_state).tolist()
        print(f"Successfully read task TSV cache: {tsv_path}")
        print(f"Randomly extracted {len(prompts)} prompts")
        return prompts

    except FileNotFoundError as e:
        print(f"Error: {str(e)}")
        return []
    except Exception as e:
        print(f"Error occurred while reading task prompts: {str(e)}")
        return []






def get_gcc3m(num_samples):
    # 读取gcc3m
    try:
        df = pd.read_csv(TSV_FILE_PATH, sep='\t', encoding='utf-8')
        print(f"Successfully read TSV file: {TSV_FILE_PATH}")
        print(f"Total number of rows: {len(df)}")
        print(f"Column names: {list(df.columns)}")

        if 'caption' not in df.columns:
            raise KeyError("Column 'caption' not found in TSV.")

        n = num_samples
        prompts = df['caption'].dropna().sample(n=n, random_state=None).tolist()
        print(f"Randomly extracted {len(prompts)} prompts from GCC3M")

        return prompts

    except FileNotFoundError:
        print(f"Error: File {TSV_FILE_PATH} does not exist.")
        return []
    except Exception as e:
        print(f"Error occurred while reading the file: {str(e)}")
        return []

def get_gcc3m_t(num_samples):
    try:
        df = pd.read_csv(TSV_FILE_PATH, sep='\t', encoding='utf-8')
        print(f"Successfully read TSV file: {TSV_FILE_PATH}")
        print(f"Total number of rows: {len(df)}")
        print(f"Column names: {list(df.columns)}")
        
        prompts = df['caption'].head(num_samples).tolist()
        print(f"Extracted {len(prompts)} prompts from GCC3M")
        
        return prompts
    
    except FileNotFoundError:
        print(f"Error: File {TSV_FILE_PATH} does not exist.")
        return []
    except Exception as e:
        print(f"Error occurred while reading the file: {str(e)}")
        return []




def _check_and_normalize_prompt(prompt, max_words=30):
    if not isinstance(prompt, str):
        return None, False
    text = " ".join(prompt.strip().split())  # 清理多余空白
    if not text:
        return None, False
    words = text.split(" ")
    if len(words) > max_words:
        return " ".join(words[:max_words]), True
    return text, False
def get_task(num_samples):
    try:
        truncated_count = 0
        invalid_count = 0
        prompts = []
        with open(TASK_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                prompt = item.get("prompt")

                checked, truncated = _check_and_normalize_prompt(prompt)

                if checked is None:
                    invalid_count += 1
                    continue

                prompts.append(checked)
                if truncated:
                    truncated_count += 1

                if len(prompts) >= num_samples:
                    break
        print(f"Successfully read JSONL file: {TASK_PATH}")
        # print(f"Extracted {len(prompts)} prompts")
        return prompts

    except FileNotFoundError:
        print(f"Error: File {TASK_PATH} does not exist.")
        return []
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format in file, {str(e)}")
        return []
    except Exception as e:
        print(f"Error occurred while reading the file: {str(e)}")
        return []
def get_loaders(name, num_samples=50):
    if name == 'gcc3m':
        return get_gcc3m(num_samples)
    if name == "gcc3m1":
        return get_gcc3m_t(num_samples)
    if name == 'task_aware_cat':
        return get_task_random_cat(num_samples) 
    if name == "task_aware_fruit":
        return get_task_random_fruit(num_samples) 
    raise ValueError(f"Unknown dataset: {name}")


