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
│   ├── Chatbot.npy
│   ├── PPE.csv
│   ├── PPE.npy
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

**PPE.csv**  is the dataset download from huggingface. ([lmarena-ai/PPE-Human-Preference-V1 · Datasets at Hugging Face](https://huggingface.co/datasets/lmarena-ai/PPE-Human-Preference-V1)).

**Chatbot.npy** and **PPE.npy** is the ground-truth for our experiments.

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
| #Response logs                | 33000   | 16038 |
| #Response logs per model      | 1650.0  | 801.9 |
| #Response logs per model pair | 173.68  | 89.10 |

Since the true abilities are not available in real-world scenarios, we use *the results estimated from the full dataset by m-ELO* as the ground truth

To generate the ground_truth, please use the following instruction:

```train
python prepare.py --method=m-ELO --data_path=data/chatbot.csv --is_simu=False --device=cuda
```

>**data_path** is the dataset used in the experiment, including **data/Chatbot.csv** and **data/PPE.csv**. 
>
>The output is **data/Chatbot.npy** and **data/PPE.npy**.

## Running

To run my model, please use the following instruction:

```train
python main.py --method=m-ELO --select_method=D-optim --data_path=data/chatbot.csv --is_simu=True --device=cuda
```

>**method** can choose the estimation for ELO scores, including random, **m-ELO**, **ELO**
>
>**select_method** controls the selection method for model pairs, including **Random**, **Nearest**,**Ada-Pair**, **A-optim**, **D-optim**
>
>**seed** controls the seed for the experiments, we set the seeds as [2023,2024,2025,2026,2027].
>
>**data_path** is the dataset used in the experiment, including **data/Chatbot.csv** and **data/PPE.csv**. 
>
>**is_simu** controls the sampling for model pair, **True** means we will simulate based on the real model abilities and False means conducting without-replacement random sampling on the real competition results in the dataset.

## Results
The results is shown below:
![fig1](fig/fig1.png)

Method| Chatbot | PPE | Real | Simu | ELO | m-ELO | Total |
| ------ | ------- | ----- | ------ | ------- | ----- | ------ | ------- | 
|Random| 0.8797| 0.8021| 0.8501| 0.8316| 0.8379 |0.8439| 0.8409|
|Nearest|0.8825|0.7995|0.8422|0.8398|0.8412|0.8407|0.8410|
|Ada-Pair|0.8835|0.8040|0.8452|0.8423|0.8379|0.8496|0.8437|
|A-optim|0.8880|0.8033|0.8494|0.8418|0.8406|0.8506|0.8456|
|D-optim|**0.8941**|**0.8122**|**0.8596**|**0.8466**|**0.8486**|**0.8577**|**0.8531**|
## Contributing

>📋  We use the MIT License.
