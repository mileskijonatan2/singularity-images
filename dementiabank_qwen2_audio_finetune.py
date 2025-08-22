import os
import torch, gc
from PIL import Image
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from IPython.display import Audio, display
from urllib.request import urlopen
from io import BytesIO
import librosa
import gdown
import subprocess
from datasets import Dataset
import pandas as pd
import json
import random
from torchvision.transforms.functional import to_pil_image, resize
from torch.utils.data import DataLoader
import numpy as np
from typing import List, Dict, Any, Tuple
import math
from peft import LoraConfig
from peft import get_peft_model
from transformers import TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score, classification_report

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

debug = False

class AudioDataCollator:
    def __init__(self, processor, task_prompt: str, max_length: int = None, audio_path='/workspace/data/DementiaBank/audio/{}/cookie/raw/{}.mp3'):
        self.processor = processor
        self.task_prompt = task_prompt
        self.max_length = max_length or processor.feature_extractor.n_samples
        self.sampling_rate = processor.feature_extractor.sampling_rate
        self.audio_path = audio_path

    def process_audio(self, start_end: Tuple, id:str, label:str) -> Tuple:
        """Process a single audio file."""
        try:
            # Load audio from URL
            """audio, sr = librosa.load(
                BytesIO(urlopen(audio_url).read()),
                sr=self.sampling_rate
            )"""
            start_time = start_end[0]
            end_time = start_end[1]
            duration = end_time - start_time
            start_time = start_time / 1000
            duration = math.ceil(duration / 1000)

            label = 'Control' if label == 'control' else 'Dementia'

            audio, sr = librosa.load(self.audio_path.format(label, id), sr=None, offset=start_time, duration=duration)
            target_sr = 16000
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
            sr = target_sr

            # Truncate or pad audio
            if len(audio) > self.max_length:
                if debug:
                    print(f"Audio length ({len(audio)}) exceeds max_length ({self.max_length}). Truncating")
                audio = audio[:self.max_length]
            # else: # better to allow for padding in the processor, perhaps
            #     audio = np.pad(audio, (0, self.max_length - len(audio)), mode='constant')

            return audio.astype(np.float32), self.audio_path.format(label, id)  # Ensure float32 for compatibility
        except Exception as e:
            raise RuntimeError(f"Error processing audio from {id}")

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        valid_examples = []
        audios = []
        combined_texts = []  # Combined prompt and caption for decoder-only model

        # Process each example
        for example in examples:
            try:
                # Process audio
                # 'id', 'transcript', 'start-end', 'class'
                audio, url = self.process_audio(example["start-end"], example['id'], example['class'])
                audios.append(audio)

                # Combine prompt and caption into a single input sequence
                conversation = [
                    {"role": "user", "content": [
                        {"type": "audio", "audio_url": url},
                        {"type": "text", "text": self.task_prompt.format(example['transcript'])}
                    ]},
                    {"role": "assistant", "content": example["class"]}  # Caption
                ]
                combined_text = self.processor.apply_chat_template(
                    conversation, add_generation_prompt=False, tokenize=False
                )
                combined_texts.append(combined_text)

                valid_examples.append(example)
            except Exception as e:
                print(f"Failed to process {example['id']}: {str(e)}")
                continue

        if not valid_examples:
            raise ValueError("NO valid errors in batch")

        if debug:
            # Debugging: Validate inputs
            print(f"\n=== Debugging Inputs ===")
            print(f"Number of combined texts: {len(combined_texts)}")
            print(f"Number of audios: {len(audios)}")

        # Process combined inputs with the processor
        try:
            inputs = self.processor(
                text=list(combined_texts),
                audios=list(audios),
                return_tensors="pt",
                padding=True
            )
        except Exception as e:
            print(f"Processor error: {str(e)}")
            raise

        labels = inputs["input_ids"].clone()

        # Debugging: Print the input IDs and tokenized data
        if debug:
            print(f"\n=== Debugging Inputs ===")
            print(f"Input IDs:\n{inputs['input_ids']}")
            print(f"Input IDs Shape: {inputs['input_ids'].shape}")
            print(f"Input IDs Type: {type(inputs['input_ids'])}")
            print(f"Input features: {inputs}")

        # Mask the prompt portion dynamically for each example
        for i in range(len(combined_texts)):
            try:
                # Ensure we handle indexing correctly
                input_ids_row = inputs["input_ids"][i]
                if debug:
                    print(f"\nProcessing example {i}")
                    print(f"Input IDs for this example: {input_ids_row}")
                # Find the tokenized sequence for "<|im_start|>assistant"
                assistant_start_tokens = self.processor.tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)
                if debug:
                    print(f"Assistant Start Token IDs: {assistant_start_tokens}")

                # Search for the sequence of tokens in the input
                assistant_start_idx = -1
                for j in range(len(input_ids_row) - len(assistant_start_tokens) + 1):
                    if torch.equal(input_ids_row[j : j + len(assistant_start_tokens)], torch.tensor(assistant_start_tokens)):
                        assistant_start_idx = j
                        break

                if debug:
                    print(f"Assistant Start Index: {assistant_start_idx}")

                if assistant_start_idx != -1:  # Check if the sequence exists in the input
                    # Mask everything before the start of the assistant's response
                    labels[i, :assistant_start_idx + len(assistant_start_tokens)] = -100
                else:
                    # Fallback if the sequence is not found
                    print(f"Warning: '<|im_start|>assistant' not found in input for example {i}.")
                    labels[i, :] = -100  # Mask entire sequence if the sequence is missing
            except Exception as e:
                print(f"Error processing example {i}: {str(e)}")

        return {
            "input_ids": inputs.input_ids,
            "attention_mask": inputs.attention_mask,
            #"input_features": inputs.input_features,
            #"feature_attention_mask": inputs.feature_attention_mask,
            "labels": labels
        }

def download_audios():
    # Audios download
    file_id = "1Mgv9wVvH7Az1imX3T4MYZin2-c841ksS"
    output_name = "dementia_audios.7z"
    gdown.download(f"https://drive.google.com/uc?id={file_id}", output_name, quiet=False)

    #Unzip files
    subprocess.run(["7z", "x", "/workspace/dementia_audios.7z"], check=True) # configure path


def read_datasets(path):
    with open(path, "r") as file:
        data = json.load(file)

    # random seed for reproducibility
    random.seed(42)
    random.shuffle(data)

    train, eval, test = data[:int(len(data) * 0.75)], data[int(len(data) * 0.75):int(len(data) * 0.8)], data[int(len(data) * 0.8):]

    train_sentences = []
    for item in train:
        train_sentences.extend(list(item.values())[0])

    random.shuffle(train_sentences)

    df = pd.DataFrame(train_sentences, columns=['id', 'transcript', 'start-end', 'class'])
    df = df.dropna()
    df_dementia = df[df['class'] == 'dementia']
    df_control = df[df['class'] == 'control']
    df_dementia_downsampled = df_dementia.sample(n=len(df_control), random_state=42)
    df_balanced = pd.concat([df_dementia_downsampled, df_control])
    df = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

    train_dataset = Dataset.from_pandas(df)

    eval_sentences = []
    for item in eval:
        eval_sentences.extend(list(item.values())[0])

    eval_df = pd.DataFrame(eval_sentences, columns=['id', 'transcript', 'start-end', 'class'])
    eval_df = eval_df.dropna()
    eval_dataset = Dataset.from_pandas(eval_df)

    test_sentences = []
    for item in test:
        test_sentences.extend(list(item.values())[0])

    test_df = pd.DataFrame(test_sentences, columns=['id', 'transcript', 'start-end', 'class'])
    test_df = test_df.dropna()
    test_dataset = Dataset.from_pandas(test_df)

    return train_dataset, eval_dataset, test_dataset


TASK_PROMPT = "Is this pair of audio and transcript control or dementia patient: {}\nAnswer:"

def run_example(audio_path:str, transcript:str, start_end: Tuple, id:str, label:str):
    """
    Runs inference on an audio file and prints the result.
    """
    try:
        # Load audio
        #audio_data, sampling_rate = librosa.load(BytesIO(urlopen(audio_url).read()), sr=None)
        start_time = start_end[0]
        end_time = start_end[1]
        duration = end_time - start_time
        start_time = start_time / 1000
        duration = math.ceil(duration / 1000)

        label = 'Control' if label == 'control' else 'Dementia'

        audio_data, sr = librosa.load(audio_path.format(label, id), sr=None, offset=start_time, duration=duration)
        target_sr = 16000
        audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
        sampling_rate = sr

        # Play audio
        #display(Audio(audio_data, rate=sampling_rate))

        # Prepare conversation
        conversation = [
            {"role": "user", "content": [
                {"type": "audio", "audio_url": audio_path.format(label, id)},
                {"type": "text", "text": TASK_PROMPT.format(transcript)},
            ]}
        ]

        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        if debug:
          print(f"Templated text:\n{text}")

        audios = []

        for message in conversation:
          if isinstance(message["content"], list):
              for ele in message["content"]:
                  if ele["type"] == "audio" and "audio_url" in ele:
                      try:
                          # Confirm the sampling rate
                          sr = int(processor.feature_extractor.sampling_rate)

                          # Load and append audio
                          audio_data, sr_loaded = librosa.load(
                              ele["audio_url"], sr=None
                          )

                          from librosa import resample

                          # Resample audio data to match the processor's sampling rate
                          audio_data = resample(audio_data, orig_sr=sr_loaded, target_sr=sr)

                          if debug:
                              print(f"Loaded with sample rate {sr_loaded}")

                          audios.append(audio_data)

                      except Exception as e:
                          print(f"Failed to process audio from {ele['audio_url']}: {e}")

          inputs = processor(
              text=text,
              audios=audios,
              return_tensors="pt",
              padding=True,
              truncation=True,
              # max_length=512
          ).to("cuda")

          generate_ids = model.generate(**inputs, max_new_tokens=256)

          print(f"Input shape: {inputs.input_ids.size(1)}, Generated shape: {generate_ids.shape}")

          generate_ids = generate_ids[:, inputs.input_ids.size(1):]
          response = processor.batch_decode(
              generate_ids,
              skip_special_tokens=True,
              clean_up_tokenization_spaces=False
          )[0]

          return response

    except Exception as e:
      print(f"An error occured: {e}")


def run_model_evaluation(dataset, audio_path):
    true, preds = [], []
    for example in dataset:
        #audio = example["url"]
        results = run_example(audio_path, example['transcript'], example['start-end'], example['id'], example['class'])
        true.append(example['class'])
        preds.append(results)
        #print(f"Ground truth answer: {example['class']}")
        #print("\n")

    print(f"Accuracy: {accuracy_score(true, preds):.3f}")
    print(f"Precision: {precision_score(true, preds, pos_label='dementia'):.3f}")
    print(f"Recall: {recall_score(true, preds, pos_label='dementia'):.3f}")
    print(f"F1 Score: {f1_score(true, preds, pos_label='dementia'):.3f}")
    print(classification_report(true, preds))
    return


if __name__ == "__main__":
    # Audios download
    download_audios()

    data_path = "/workspace/cleaned-sentence-level-json.json" # configure later if needed
    train_dataset, eval_dataset, test_dataset = read_datasets(data_path)

    audio_path = '/workspace/data/DementiaBank/audio/{}/cookie/raw/{}.mp3'

    model_id = "Qwen/Qwen2-Audio-7B-Instruct"
    torch_dtype = torch.bfloat16

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,  # bfloat16 if on ampere, lovelace, ada or hopper
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4")

    processor = AutoProcessor.from_pretrained(model_id)

    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        quantization_config=quant_config,
        device_map='auto',
    )

    data_collator = AudioDataCollator(
        processor=processor,
        task_prompt="Is this pair of audio and transcript control or dementia patient: {}\nAnswer: ",
        audio_path=audio_path
    )

    data_loader = DataLoader(
        train_dataset,
        batch_size=16,
        collate_fn=data_collator,
        shuffle=True
    )

    lora_config = LoraConfig(
        r=32,
        lora_alpha=32,
        use_rslora=True,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)

    lr = 2e-5

    epochs = 20
    schedule = 'constant'

    batch_size = 16

    run_name = f"dementia-{lr}_lr-{epochs}_epochs-{schedule}_schedule"

    training_args = TrainingArguments(
        # max_steps=1,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=1,
        # warmup_steps=50, #comment in only if you have a lot more than 50 samples.
        learning_rate=lr,
        weight_decay=0.01,
        logging_steps=0.1,
        output_dir="fine-tuned-model",
        eval_strategy="steps",
        eval_steps=0.2,
        lr_scheduler_type=schedule,
        # save_strategy="steps",
        # save_steps=250,
        # save_total_limit=1,
        # fp16=True, #if using Colab, but then you need to use bitsandbytes quantization too.
        bf16=True,
        # hub_model_id="Trelis/Qwen-song-birds",
        remove_unused_columns=False,
        report_to="tensorboard",
        run_name=run_name,
        logging_dir=f"./logs/{run_name}",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}  # causes issues to set True for Qwen, although
    )

    trainer = Trainer(
        model=model,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args
    )

    trainer.train()

    model.eval()

    run_model_evaluation(eval_dataset, audio_path)

