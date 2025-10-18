from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer, AutoTokenizer
from datasets import load_dataset

# 加载模型
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")

# 加载数据集
dataset = load_dataset("glue", "mrpc")
train_set = dataset["train"]
eval_set = dataset["validation"]

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# 数据预处理函数
def tokenize(batch):
    return tokenizer(batch["sentence1"], batch["sentence2"], padding="max_length", truncation=True)

train_set = train_set.map(tokenize, batched=True)
eval_set = eval_set.map(tokenize, batched=True)

training_args = TrainingArguments(
    output_dir="./results",             # 输出目录
    num_train_epochs=3,                 # 训练轮数
    per_device_train_batch_size=16,     # 每个GPU的批次大小
    per_device_eval_batch_size=64,      # 验证批次大小
    evaluation_strategy="epoch",        # 每个epoch后评估
    save_strategy="epoch",              # 每个epoch后保存模型
    learning_rate=2e-5,                 # 学习率
    weight_decay=0.01,                  # 权重衰减
    fp16=True,                          # 混合精度训练
    logging_dir="./logs",               # 日志目录
    report_to="tensorboard",            # 日志工具
    load_best_model_at_end=True,        # 训练结束加载最佳模型
    metric_for_best_model="accuracy",   # 最佳模型指标
)

import numpy as np
from sklearn.metrics import accuracy_score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_set,
    eval_dataset=eval_set,
    compute_metrics=compute_metrics,  # 自定义评估函数
)

trainer.train()