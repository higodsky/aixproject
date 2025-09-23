```python
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Page config
st.set_page_config(page_title="Leaf Classification App", layout="wide")

# Sample data
@st.cache_data
def load_sample_data():
    data = {
        'width': [5.0, 4.5, 6.0, 5.5, 4.8, 5.2, 6.5, 5.1, 5.9, 4.7],
        'length': [10.0, 9.5, 12.0, 10.5, 8.0, 11.0, 14.0, 9.0, 13.0, 10.2],
        'type': ['나란히 맥', '나란히 맥', '그물맥', '나란히 맥', '그물맥', 
                 '나란히 맥', '그물맥', '나란히 맥', '그물맥', '나란히 맥']
    }
    return pd.DataFrame(data)

# Initialize model
@st.cache_resource
def init_model():
    df = load_sample_data()
    le = LabelEncoder()
    y = le.fit_transform(df['type'])
    X = df[['width', 'length']]
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model, le

# Main function
def main():
    st.title('🍃 나뭇잎 맥 분류 시스템')
    
    # Sidebar menu
    menu = st.sidebar.selectbox(
        "메뉴 선택",
        ["소개", "데이터 시각화", "맥 분류하기"]
    )

    if menu == "소개":
        st.write("### 나뭇잎 맥 분류 시스템 소개")
        st.write("""
        이 앱은 나뭇잎의 가로/세로 길이를 입력받아 나란히 맥인지 그물맥인지 분류합니다.
        - 나란히 맥: 잎맥이 나란히 뻗은 형태
        - 그물맥: 잎맥이 그물처럼 얽힌 형태
        """)
        
        st.image("https://i.imgur.com/placeholder.jpg", caption="나뭇잎 맥 유형")

    elif menu == "데이터 시각화":
        st.write("### 데이터 분포 시각화")
        df = load_sample_data()
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter(df, x='width', y='length', color='type',
                           title='나뭇잎 크기 분포')
            st.plotly_chart(fig)
            
        with col2:
            fig = px.box(df, x='type', y='width', title='유형별 가로 길이 분포')
            st.plotly_chart(fig)

    elif menu == "맥 분류하기":
        st.write("### 나뭇잎 맥 분류")
        
        col1, col2 = st.columns(2)
        
        with col1:
            width = st.number_input("가로 길이(cm)", 1.0, 10.0, 5.0, 0.1)
            length = st.number_input("세로 길이(cm)", 1.0, 20.0, 10.0, 0.1)
            
        with col2:
            if st.button("분류하기"):
                try:
                    model, le = init_model()
                    prediction = model.predict([[width, length]])
                    result = le.inverse_transform(prediction)[0]
                    
                    st.success(f"예측 결과: {result}")
                    
                    # 신뢰도 표시
                    proba = model.predict_proba([[width, length]])
                    st.write(f"신뢰도: {proba.max():.2%}")
                    
                except Exception as e:
                    st.error(f"오류가 발생했습니다: {str(e)}")

if __name__ == "__main__":
    main()
```