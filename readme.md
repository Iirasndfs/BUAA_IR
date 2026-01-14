## 数据集

**链接**：https://github.com/YiDai-03/Chinese_NLP_Dataset/tree/master/PeopleDaily-NER

**data/renminribao2014下也有**

**数据集预处理**

```
python process_rmrb.py
```



## 训练

**共四种模型**

- **BiLSTM**
- **BiLSTM+CRF**
- **BERT**
- **BERT+CRF**

```
#BiLSTM
python main.py --model bilstm  --learning_rate 1e-2 --num_train_epochs 20
#BiLSTM+CRF
python main.py --model bilstm  --crf --learning_rate 1e-2 --num_train_epochs 20
#BERT
python main.py --model bert
#BERT+CRF
python main.py --model bert --crf
```

## 测试

```
#BiLSTM
python main.py --model bilstm  --mode test
#BiLSTM+CRF
python main.py --model bilstm  --crf --mode test
#BERT
python main.py --model bert --mode test
#BERT+CRF
python main.py --model bert --crf --mode test
```
**注意网络通畅**
