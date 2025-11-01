import streamlit as st
import pandas as pd
import numpy as np
import pickle
import pathlib
from pathlib import Path
import joblib
import shap
import matplotlib.pyplot as plt
import matplotlib
import sklearn
import xgboost
from xgboost import XGBClassifier

# 设置页面标题
st.set_page_config(
    page_title="真菌感染预测系统", 
    page_icon="🩺",
    layout="wide"
)
st.title("真菌感染预测系统")

# 加载模型
model = joblib.load('xgb_model.pkl')

# 侧边栏 - 关于
st.sidebar.header("关于")
st.sidebar.info("""
输入患者的相关参数，系统将计算真菌感染发生的概率。
""")

# 风险等级解释
st.sidebar.subheader("风险等级说明")
st.sidebar.markdown("""
- **低风险**: < 20% 
- **中度风险**: 20% - 50% 
- **高风险**: > 50% 
""")

# 主界面
st.header("请输入患者参数")

# 创建输入表单
with st.form("prediction_form"):
    # 使用多列布局
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("实验室指标")
        # 实验室指标输入
        wbc = st.number_input(
            "白细胞计数 (10^9/L)",
            min_value=0.0,
            max_value=50.0,
            value=10.0,
            step=0.1,
            help="正常范围: 4.0-10.0 × 10^9/L"
        )
        crp = st.number_input(
            "C反应蛋白 (mg/L)",
            min_value=0.0,
            max_value=500.0,
            value=5.0,
            step=0.1
        )
        il6 = st.number_input(
            "白细胞介素-6 (pg/mL)",
            min_value=0.0,
            max_value=1000.0,
            value=10.0,
            step=0.1
        )
        pct = st.number_input(
            "降钙素原 (ng/mL)",
            min_value=0.0,
            max_value=100.0,
            value=0.1,
            step=0.01
        )
        
    with col2:
        st.subheader("患者特征")
        # 是否老龄选择
        elderly = st.selectbox(
            "老年患者(≥65岁)",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        # 疾病分类选择
        disease_type = st.selectbox(
            "疾病类型",
            options=[
                ("其他", 0),
                ("呼吸系统疾病", 1),
                ("肿瘤", 2),
                ("妇科疾病", 3),
                ("骨科与创伤", 4),
                ("心血管疾病", 6),
                ("神经系统疾病", 7),
                ("消化系统疾病", 8),
                ("代谢性疾病", 9),
                ("泌尿系统疾病", 10),
                ("感染性疾病", 11),
                ("耳鼻喉疾病", 12),
                ("眼科疾病", 13),
                ("皮肤科疾病", 14),
                ("血液系统疾病", 15),
                ("康复科", 16),
                ("重症监护室", 17),
                ("老年科", 18),
                ("普通内科", 19),
                ("中医与全科医学", 20)
            ],
            format_func=lambda x: x[0]
        )[1]
        
        # 发热状态
        fever_status = st.selectbox(
            "发热状态",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        # 细菌感染
        bacterial_infection = st.selectbox(
            "细菌感染",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0]
        )[1]
    
    with col3:
        st.subheader("医疗干预")
        # 抗菌药物使用相关
        antimicrobial_use = st.selectbox(
            "抗菌药物使用",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        urinary_catheter = st.selectbox(
            "导尿管使用",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        combination_therapy = st.selectbox(
            "联合抗菌治疗",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        special_class_antimicrobial = st.selectbox(
            "特殊级抗菌药物使用",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        restricted_antimicrobial = st.selectbox(
            "限制级抗菌药物使用",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        central_venous_catheter = st.selectbox(
            "中心静脉导管",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0]
        )[1]
        
        mechanical_ventilation = st.selectbox(
            "机械通气",
            options=[("否", 0), ("是", 1)],
            format_func=lambda x: x[0],
            help="患者是否需要机械通气支持"
        )[1]
    
    # 提交按钮
    submitted = st.form_submit_button("预测真菌感染风险")
    
    if submitted:
        # 创建输入数据框 - 按照模型训练时的特征顺序
        input_data = pd.DataFrame([[
            wbc, crp, il6, pct, elderly, combination_therapy, urinary_catheter,
            disease_type, fever_status, mechanical_ventilation, central_venous_catheter, antimicrobial_use,
            bacterial_infection, restricted_antimicrobial, special_class_antimicrobial,
        ]], columns=[
            'WBC', 'CRP', 'IL6', 'PCT', 'Elderly', 'Combination antimicrobial therapy', 'Urinary catheterization',
            'Disease type', 'Fever status', 'Mechanical ventilation', 'Central venous catheter (CVC)', 'Antimicrobial use',
            'Bacterial infection',
            'Restricted antimicrobial use', 'Special-class antimicrobial use'
        ])
        
        # 预测概率
        try:
            proba = model.predict_proba(input_data)[0][1]  # 获取真菌感染的概率
            
            # 显示结果
            st.subheader("预测结果")
            
            # 使用进度条和指标显示概率
            col_res1, col_res2 = st.columns([1, 3])
            with col_res1:
                st.metric(label="真菌感染概率", value=f"{proba:.1%}")
            with col_res2:
                st.progress(float(proba))
            
            # 风险等级评估
            if proba > 0.5:
                st.error("高风险")
            elif proba > 0.2:
                st.warning("中度风险")
            else:
                st.success("低风险")
            
            # 详细解释
            st.markdown("### 临床实践建议")
            if proba > 0.5:
                st.markdown("""
                - **立即执行**:
                  - 进行真菌培养、G试验和GM试验
                  - 考虑开始经验性抗真菌治疗
                  - 评估免疫状态和基础疾病
                
                - **监测管理**:
                  - 每日监测感染指标变化
                  - 评估导管使用必要性
                  - 审查抗菌药物使用方案
                """)
            elif proba > 0.2:
                st.markdown("""
                - **进一步检查**:
                  - 进行真菌相关实验室检查
                  - 评估免疫状态和基础疾病
                  - 定期复查感染指标
                
                - **预防措施**:
                  - 评估抗菌药物使用合理性
                  - 评估导管使用必要性
                  - 加强感染监测
                """)
            else:
                st.markdown("""
                - **常规管理**:
                  - 继续当前治疗方案
                  - 监测感染指标变化
                  - 如症状加重及时复查
                
                - **预防建议**:
                  - 合理使用抗菌药物
                  - 避免不必要的导管使用
                  - 加强基础护理
                """)
                
        except Exception as e:
            st.error(f"预测错误: {str(e)}")

# 添加使用说明
st.markdown("---")
st.subheader("使用说明")
st.markdown("""
1. 在表单中输入患者的所有参数
2. 系统将计算并显示真菌感染的概率和风险等级

**参数说明**:
- **实验室指标**: 患者当前的实验室检验数值
- **患者特征**: 患者的基本情况和疾病信息
- **医疗干预**: 患者接受的医疗措施和药物使用情况
""")

# 添加页脚
st.markdown("---")
st.caption("© 真菌感染预测模型")