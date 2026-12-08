#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib


# In[2]:


economy=pd.read_csv('india_macro_worldbank.csv')


# In[3]:


economy=pd.read_csv('india_macro_worldbank.csv')


# In[4]:


economy


# In[5]:


economy.describe()


# In[6]:


economy.isnull().sum()


# In[7]:


economy.duplicated().sum()


# In[8]:


economy['year'].value_counts().plot()


# In[9]:


economy.groupby('year')['gdp_usd'].sum().plot()


# In[10]:


economy.groupby('year')['gdp_growth'].sum().plot()


# In[11]:


sum(economy['exports_pct_gdp']) 


# In[12]:


sum(economy['imports_pct_gdp']) 


# In[13]:


economy['GNP']=economy['gdp_usd']+economy['imports_pct_gdp']-economy['exports_pct_gdp']


# In[14]:


economy


# In[15]:


economy.drop(columns=['cpi', 'unemployment', 'gov_consumption', 'current_account'], inplace=True)


# In[16]:


economy.groupby('year')['GNP'].sum().plot()


# In[17]:


x=economy[['year']]


# In[18]:


y=economy[['gdp_usd']]


# In[19]:


#data split in train and test data 

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,shuffle=False )


# In[20]:


x_test


# In[21]:


model=LinearRegression()


# In[22]:


model.fit(x_train,y_train)


# In[23]:


model.predict(x_test)


# In[24]:


model.predict([[2026]])


# In[25]:


model.predict([[2032]])


# In[26]:


economy['y_predict']=model.predict(x)


# In[27]:


economy


# In[28]:


economy.groupby('year')['y_predict'].sum().plot()


# In[29]:


y_predict = model.predict(x_test)


# In[30]:


mae = mean_absolute_error(y_test, y_predict)


# In[31]:


mae


# In[32]:


joblib.dump(model,'economy.pkl1')


# In[ ]:




