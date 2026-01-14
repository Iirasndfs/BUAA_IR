import torch
import torch.nn as nn
import copy
from transformers import BertModel, BertPreTrainedModel
from .crf import CRF


class BERTforNER_CRF(BertPreTrainedModel):

    def __init__(self, config, use_crf=False):
        super(BERTforNER_CRF, self).__init__(config)
        self.config = config
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(self.config.hidden_dropout_prob)
        self.classifier = nn.Linear(self.config.hidden_size, self.config.num_labels)

        self.use_crf = use_crf
        if self.use_crf:
            self.crf = CRF(self.config.num_labels)

        self.init_weights()
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, pred_mask=None, input_labels=None):
        outputs = self.bert(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            token_type_ids=token_type_ids
        )
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        # (batch_size, max_seq_length, num_labels)
        emissions = self.classifier(sequence_output)        

        if self.use_crf:
            crf_pred_mask = pred_mask.bool()
            # 确保序列开始和结束位置被包含
            crf_pred_mask[:, 0] = True  # [CLS]位置
            crf_pred_mask[:, -1] = True  # [SEP]位置
            # 使用CRF解码
            crf_seq = self.crf.decode(emissions, crf_pred_mask)
            # 处理解码结果，移除[CLS]和[SEP]位置的结果并填充
            max_len = pred_mask.size(1)
            processed_seq = []
            for i, seq in enumerate(crf_seq):
                # 移除[CLS]和[SEP]位置的预测，只保留实际字符的预测
                actual_seq = seq[1:-1]  # 移除首尾
                # 确保序列长度与pred_mask一致，用-100填充
                padded_seq = actual_seq + [-100] * max(0, max_len - len(actual_seq) - 2)
                processed_seq.append(padded_seq)
            pred = torch.tensor(processed_seq, device=input_ids.device, dtype=torch.long)
        else:
            pred = torch.argmax(emissions, dim=-1)

        
        outputs = (pred, ) # (batch_size, max_seq_length)

        if input_labels is not None:  #训练时计算损失
            if self.use_crf:
                crf_pred_mask_bool = pred_mask.bool()
                crf_pred_mask_bool[:, 0] = True  # [CLS]位置
                crf_pred_mask_bool[:, -1] = True  # [SEP]位置
                crf_labels = input_labels.clone()
                # 检查并修正标签值，确保其在有效范围内
                # 将小于0的标签（如-100）修正为0
                crf_labels = torch.clamp(crf_labels, min=0)
                max_valid_label = self.config.num_labels - 1
                crf_labels = torch.clamp(crf_labels, max=max_valid_label)
                loss = -1 * self.crf(emissions, crf_labels, crf_pred_mask_bool) #crf情况下计算负对数似然作为损失
            else:
                loss_fct = nn.CrossEntropyLoss()  
                if pred_mask is not None:
                    pred_pos = pred_mask.view(-1) == 1 #找有效位置
                    logits = emissions.view(-1, self.config.num_labels)[pred_pos] #取有效位置的预测
                    labels = input_labels.view(-1)[pred_pos] #有效位置标签
                    loss = loss_fct(logits, labels)  #计算交叉熵损失
                else:
                    loss = loss_fct(emissions.view(-1, self.config.num_labels), input_labels.view(-1))
            
            outputs += (loss, )
            
        return outputs # (pred, loss)