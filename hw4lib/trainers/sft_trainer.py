"""Response-only supervised fine-tuning for the P1 decoder."""
import json
import math
import yaml
from pathlib import Path

import torch
from torch import nn
from tqdm.auto import tqdm

from .base_trainer import BaseTrainer
from ..decoding.sequence_generator import SequenceGenerator
from ..utils.webnlg import format_webnlg_prompt, score_webnlg


class SFTTrainer(BaseTrainer):
    """Train a decoder on prompt/response pairs.

    Reuses the P1 decoder and greedy generation.
    """
    def __init__(self, model, tokenizer, config, run_name, config_file, device=None):
        super().__init__(model, tokenizer, config, run_name, config_file, device)
        self.best_metric = -float("inf")  # Higher Kaggle score is better.
        self.amp_enabled = bool(config["training"].get("amp", True)) and torch.device(self.device).type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

    def _init_experiment(self, run_name, config_file):
        """Provided: use a new output directory, or explicitly resume an existing run."""
        from time import time_ns
        root = (
            Path(self.config.get("output_dir", "expts"))
            .expanduser()
            .resolve()
            / run_name
        )
        resume = self.config["training"].get("resume", False)
        if resume:
            last_checkpoint = root / "checkpoints" / "last.pth"
            if not last_checkpoint.is_file():
                raise FileNotFoundError(
                    f"Cannot resume: {last_checkpoint} was not found. "
                    "If training stopped before the first checkpoint, set this run's resume flag to false and rerun."
                )
        else:
            if root.exists():
                # Preserve any experiment containing saved model weights.
                has_checkpoint = any(
                    path.is_file()
                    and path.suffix.lower() in {".pth", ".pt", ".ckpt"}
                    for path in root.rglob("*")
                )
                if has_checkpoint:
                    raise FileExistsError(
                        f"Experiment {run_name!r} already contains saved model weights. "
                        "Set resume to true to continue from last.pth, or choose a new run name."
                    )
                # Finish the notebook's previous W&B session before
                # moving its files.
                if self.use_wandb:
                    import wandb
                    if wandb.run is not None:
                        wandb.finish()
                archived_root = root.with_name(
                    f"{root.name}-before-first-checkpoint-{time_ns()}"
                )
                root.rename(archived_root)
                print(
                    "Note: The previous attempt has no saved checkpoint. "
                    f"Its files were preserved at {archived_root}. "
                    "Starting this experiment again from the P1 checkpoint."
                )
            root.mkdir(parents=True, exist_ok=False)
            (root / "config.yaml").write_text(yaml.safe_dump(self.config))
            (root / "model.txt").write_text(str(self.model) + "\n")
        checkpoint, attn, text = (root / part for part in ("checkpoints", "attn", "text"))
        for directory in (checkpoint, attn, text):
            directory.mkdir(exist_ok=True)
        if self.use_wandb:
            import wandb
            if wandb.run is not None:
                wandb.finish()
            self.wandb_run = wandb.init(
                project=self.config["training"].get("wandb_project", "hw4p2"),
                entity=self.config["training"].get("wandb_entity") or None,
                name=run_name, config=self.config,
                id=self.config["training"].get("wandb_run_id") or None,
                resume="must" if resume else None, dir=str(root))
        return root, checkpoint, attn, text, checkpoint / "best.pth", checkpoint / "last.pth"


    @staticmethod
    def _metrics(loss_sum, token_count):
        """Provided: perplexity here is response-token PPL, not character PPL."""
        if token_count <= 0:
            raise ValueError("No supervised response tokens")
        ce = loss_sum / token_count
        if not math.isfinite(ce):
            raise FloatingPointError("Non-finite response loss")
        return {"response_ce": ce, "response_ppl": math.exp(ce), "response_tokens": token_count}

    def _batch(self, batch):
        """Provided: move tensors and reject a batch without supervised targets."""
        inputs, labels = batch["input_ids"].to(self.device), batch["labels"].to(self.device)
        if inputs.ndim != 2 or inputs.shape != labels.shape:
            raise ValueError("input_ids and labels must have matching (B, T) shapes")
        count = int((labels != -100).sum())
        if count == 0:
            raise ValueError("Batch has no supervised response tokens")
        return inputs, labels, count

    def _train_epoch(self, dataloader):
        """Accumulate summed losses; normalize gradients by the cycle's token count.

        Handle a partial final accumulation cycle. Unscale before clipping.
        Advance the scheduler only when the optimizer step ran.
        """
        if self.optimizer is None:
            raise ValueError("Initialize the optimizer before training")
        num_batches = len(dataloader)
        if num_batches == 0:
            raise ValueError("Training dataloader must contain at least one batch")
        accumulation = self.config["training"].get("gradient_accumulation_steps", 1)
        if (
            not isinstance(accumulation, int)
            or isinstance(accumulation, bool)
            or accumulation <= 0
        ):
            raise ValueError("gradient_accumulation_steps must be a positive integer")
        clip = self.config["training"].get("gradient_clip", 1.0)
        if (
            not isinstance(clip, (float, int))
            or isinstance(clip, bool)
            or not math.isfinite(clip)
            or clip <= 0
        ):
            raise ValueError("gradient_clip must be finite and positive")

        self._bind_model_to_active_wandb()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        parameters = [
            parameter for group in self.optimizer.param_groups for parameter in group["params"]
        ]
        total_loss = 0.0
        total_tokens = 0
        cycle_tokens = 0

        with tqdm(
            dataloader, desc="[Training SFT]", dynamic_ncols=True, leave=False
        ) as batches:
            for batch_index, batch in enumerate(batches, start=1):
                inputs, labels, count = self._batch(batch)
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
                    logits, _ = self.model(inputs)
                    loss = self.criterion(logits.flatten(0, 1), labels.reshape(-1))

                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise FloatingPointError("Non-finite response loss")
                self.scaler.scale(loss).backward()
                total_loss += loss_value
                total_tokens += count
                cycle_tokens += count

                if batch_index % accumulation == 0 or batch_index == num_batches:
                    self.scaler.unscale_(self.optimizer)
                    for parameter in parameters:
                        if parameter.grad is not None:
                            parameter.grad.div_(cycle_tokens)
                    nn.utils.clip_grad_norm_(parameters, clip)
                    previous_scale = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.scaler.get_scale() >= previous_scale:
                        self.global_optimizer_step += 1
                        if self.scheduler is not None:
                            self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    cycle_tokens = 0

                batches.set_postfix(response_ce=f"{total_loss / total_tokens:.4f}", refresh=False)

        return self._metrics(total_loss, total_tokens), {}

    @torch.inference_mode()
    def _validate_epoch(self, dataloader):
        """Compute response CE from total NLL / total supervised tokens."""
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        for batch in dataloader:
            inputs, labels, count = self._batch(batch)
            logits, _ = self.model(inputs)
            total_loss += self.criterion(logits.flatten(0, 1), labels.reshape(-1)).item()
            total_tokens += count
        return self._metrics(total_loss, total_tokens)

    @torch.inference_mode()
    def generate(self, records):
        """Generate from the triples alone, using your P1 greedy decoder.

        Do not append references to prompts. Decode one unpadded prompt at a time.
        Limit total context and stop at generated EOS, excluding prompt text.
        """
        budget = self.config.get("generation", {}).get("max_new_tokens", 128)
        if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        self.model.eval()
        cache_score_fn = (
            self.model.score_cached if getattr(self.model, "use_rope", False) else None
        )
        predictions = []
        for record in records:
            prompt_ids = self.tokenizer.encode(format_webnlg_prompt(record["triples"]))
            prompt_length = len(prompt_ids)
            if not 0 < prompt_length < self.model.max_len:
                raise ValueError(
                    f"Input {record.get('id', '<unknown>')} must have at least one prompt token "
                    f"and leave room to generate within context {self.model.max_len}"
                )
            prompt = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            generator = SequenceGenerator(
                score_fn=self.model.score,
                tokenizer=self.tokenizer,
                max_length=min(self.model.max_len, prompt_length + budget),
                device=self.device,
                cache_score_fn=cache_score_fn,
            )
            sequences, _ = generator.generate_greedy(prompt)
            sequence = generator.post_process_sequence(
                sequences[0], self.tokenizer, start_index=prompt_length
            )
            response_ids = sequence[prompt_length:].tolist()
            response = self.tokenizer.decode(response_ids, skip_special_tokens=True)
            predictions.append(response.strip())
        return predictions

    def evaluate(self, dataloader, records=None):
        """Provided: combine teacher-forced response loss with generated-text metrics."""
        metrics = self._validate_epoch(dataloader)
        if records is not None:
            predictions = self.generate(records)
            scores = score_webnlg(predictions, [row["references"] for row in records])
            metrics.update(bleu=scores["bleu"], rouge_l=scores["rouge_l"],
                           kaggle_score=scores["kaggle_score"], examples=len(records))
        return metrics

    def train(self, train_dataloader, val_dataloader, dev_records):
        """Run epochs and select the best generated dev Kaggle-score checkpoint.

        Save last.pth for resuming the next epoch and best.pth for prediction.
        Log token loss and generation scores as different quantities.
        """
        if not dev_records:
            raise ValueError("Development records are required for checkpoint selection")
        epochs = self.config["training"].get("epochs")
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")

        history_path = self.expt_root / "history.json"
        for epoch in range(self.current_epoch, epochs):
            sampler = getattr(train_dataloader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            train_metrics, _ = self._train_epoch(train_dataloader)
            dev_metrics = self.evaluate(val_dataloader, dev_records)
            score = dev_metrics["kaggle_score"]
            improved = score > self.best_metric
            if improved:
                self.best_metric = score
            self.current_epoch = epoch + 1
            self._log_metrics({"train": train_metrics, "dev": dev_metrics}, self.current_epoch)

            if improved:
                self.save_checkpoint("best.pth")
            self.save_checkpoint("last.pth")
            pending_history = history_path.with_suffix(".json.tmp")
            pending_history.write_text(
                json.dumps(self.training_history, indent=2) + "\n", encoding="utf-8"
            )
            pending_history.replace(history_path)
