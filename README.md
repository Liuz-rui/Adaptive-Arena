# Fewer Battles, More Gain: An Information-Efficient Framework for Arena-based LLM Evaluation



## Requirements

Our work can **run in a normal environment (including pandas, numpy, and torch)**, you can also reconfigure the environment by following steps:

First create a Python environment python:

```setup
conda create --name ELO python=3.11.5
```

To install requirements:

```setup
pip install -r requirements.txt -f https://download.pytorch.org/whl/torch_stable.html
```

## Structure

```train

├── data/
│   ├── Chatbot.csv
|	├── PPE.csv
│
├── dataset.py
│
└── model.py
│
└── selection_strategy.py
│
└── setting.py
│
└── utils.py
│
└── prepare.py
|
└── main.py
```

**Chatbot.csv**  is the dataset download from huggingface. ([lmsys/chatbot_arena_conversations · Datasets at Hugging Face](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations)).

**PPE.csv**  is the dataset download from huggingface. ([lmarena-ai/PPE-Human-Preference-V1 · Datasets at Hugging Face](https://huggingface.co/datasets/lmarena-ai/PPE-Human-Preference-V1))

**prepare.py** is the code for generating the ground-truth.

**dataset.py** is the code for processing real data and simulating data

**model.py** is the code of estimation models (**ELO** and **m-ELO**)

**selection_strategy.py** is the code of selection strategy for the next model pair (Random, Nearest, Ada-Pair, **A-optim**, **D-optim**)

## Data Preprocessing

**！！！The preprocessing data is provided in Supplementary_material, which means you can skip this step.**

We did not perform any filtering on the data, only extracted the results from three columns: "model_a", "model_b", and "winner".  Here is the statistical information of the dataset.

| Dataset                       | Chatbot | PPE   |
| ----------------------------- | ------- | ----- |
| #Models                       | 20      | 20    |
| #Response logs                | 33132   | 16038 |
| #Response logs per model      | 1656.6  | 801.9 |
| #Response logs per model pair | 184.07  | 89.10 |

Since the true abilities are not available in real-world scenarios, we use *the results estimated from the full dataset by m-ELO* as the ground truth

To generate the ground_truth, please use the following instruction:

```train
python prepare.py --method=m-ELO --data_path=data/chatbot.csv --is_simu=False --device=cuda
```

>**data_path** is the dataset used in the experiment, including **data/Chatbot.csv** and **data/PPE.csv**. 
>
>The output is **data/Chatbot.npy** and **data/PPE.npy**.

## Results

To run my model, please use the following instruction:

```train
python main.py --method=m-ELO --select_method=D-optim --data_path=data/chatbot.csv --is_simu=True --device=cuda
```

>**method** can choose the estimation for ELO scores, including random, **m-ELO**, **ELO**
>
>**select_method** controls the selection method for model pairs, including **Random**, **Nearest**,**Ada-Pair**, **A-optim**, **D-optim**
>
>**data_path** is the dataset used in the experiment, including **data/Chatbot.csv** and **data/PPE.csv**. 
>
>**is_simu** controls the sampling for model pair, **True** means we will simulate based on the real model abilities and False means conducting without-replacement random sampling on the real competition results in the dataset.

## Contributing

>📋  We use the MIT License.
