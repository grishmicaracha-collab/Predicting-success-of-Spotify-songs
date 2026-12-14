#!/usr/bin/env python
# coding: utf-8

# In[1]:


#import statements
import pandas as pd # for working with dataframes
import seaborn as sns # for data visualization

from matplotlib import pyplot as plt # for plotting
get_ipython().run_line_magic('matplotlib', 'inline')
sns.set_style("whitegrid")

import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier



from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix 
from sklearn.model_selection import train_test_split

from sklearn.tree import export_graphviz


# In[2]:


#Reading Dataset
dataframe=pd.read_csv("J:\spotify success prediction/SpotifyFeatures.csv")


# In[3]:


#the size of the dataset
dataframe.shape


# In[4]:


#Feature Information
dataframe.info()


# In[5]:


#printing the count of missing values
dataframe.nunique()


# In[6]:


dataframe.head()


# In[7]:


dataframe.describe()


# In[8]:


#printing the features
print(dataframe.keys())


# In[9]:


#printing the count of null values
pd.isnull(dataframe).sum()


# In[10]:


dataframe.corr()


# In[11]:


#Exploratory Analysis
sns.barplot(x = 'time_signature', y = 'popularity', data = dataframe)
plt.title('Popularity Based on Time Signature')


# In[12]:


sns.barplot(x = 'key', y = 'popularity', data = dataframe)
plt.title('Popularity Based on Key')


# In[13]:


sns.barplot(x = 'mode', y = 'popularity', data = dataframe)
plt.title('Popularity Based on Mode')


# In[14]:


sns.barplot(x = 'mode', y = 'popularity', hue = 'key', data = dataframe)
plt.title('Popularity Based on Mode and Key')


# In[15]:


sns.jointplot(x = 'acousticness', y = 'popularity', data = dataframe)


# In[16]:


sns.jointplot(x = 'loudness', y = 'popularity', data = dataframe)


# In[17]:


popular_above_50 = dataframe[dataframe.popularity > 50]
sns.distplot(popular_above_50['acousticness'])
plt.title('Acoustiness for Songs with More than 50 Popularity')


# In[18]:


popular_below_50 = dataframe[dataframe.popularity < 50]
sns.distplot(popular_below_50['acousticness'])
plt.title('Acoustiness for Songs with Less than 50 Popularity')


# In[19]:


sns.distplot(popular_above_50['loudness'])
plt.title('Loudness for Songs with More than 50 Popularity')


# In[20]:


popular_below_50 = dataframe[dataframe.popularity < 50]
sns.distplot(popular_below_50['loudness'])
plt.title('Loudness for Songs with Less than 50 Popularity')


# In[21]:


popular_below_50 = dataframe[dataframe.popularity < 50]
sns.distplot(popular_below_50['instrumentalness'])


# In[22]:


popular_above_50 = dataframe[dataframe.popularity > 50]
sns.distplot(popular_above_50['instrumentalness'])


# In[23]:


#sns.pairplot(dataframe)


# In[24]:


#Feature Engineering
list_of_keys = dataframe['key'].unique()
for i in range(len(list_of_keys)):
    dataframe.loc[dataframe['key'] == list_of_keys[i], 'key'] = i
dataframe.sample(5)


# In[25]:


dataframe.loc[dataframe["mode"] == 'Major', "mode"] = 1
dataframe.loc[dataframe["mode"] == 'Minor', "mode"] = 0
dataframe.sample(5)


# In[26]:


list_of_time_signatures = dataframe['time_signature'].unique()
for i in range(len(list_of_time_signatures)):
    dataframe.loc[dataframe['time_signature'] == list_of_time_signatures[i], 'time_signature'] = i
dataframe.sample(5)


# In[27]:


dataframe.loc[dataframe['popularity'] < 57, 'popularity'] = 0 
dataframe.loc[dataframe['popularity'] >= 57, 'popularity'] = 1
dataframe.loc[dataframe['popularity'] == 1]


# In[28]:


features = [ "danceability", "duration_ms", "energy", "key", "loudness",
            "mode", "speechiness", "tempo", "time_signature", "valence"]


# In[29]:


training = dataframe.sample(frac = 0.8,random_state = 420)
X_train = training[features]
y_train = training['popularity']
X_test = dataframe.drop(training.index)[features]


# In[30]:


training = dataframe.sample(frac = 0.5,random_state = 420)
X_train = training[features]
y_train = training['popularity']
X_test = dataframe.drop(training.index)[features]


# In[31]:


X_train.shape


# In[32]:


sns.heatmap(dataframe.corr(), annot = True)


# In[33]:


#Train-Test Separation
X_train, X_valid, y_train, y_valid = train_test_split(X_train, y_train, test_size = 0.2, random_state = 420)
print(X_train.shape, X_valid.shape, y_train.shape, y_valid.shape)


# In[34]:


#Logistic Regression Model
LR_Model = LogisticRegression()
LR_Model.fit(X_train, y_train)
LR_Predict = LR_Model.predict(X_valid)
LR_Accuracy = accuracy_score(LR_Predict,y_valid)
print("Accuracy: " + str(LR_Accuracy))
print("confusion matrix")
print(confusion_matrix(LR_Predict,y_valid))


# In[35]:


print(LR_Model.intercept_)


# In[36]:


coef_dict = {}
for coef, feat in zip(LR_Model.coef_[0,:],features):
    coef_dict[feat] = coef


# In[37]:


print("Printing feature and its respective co-efficient")
coef_dict


# In[38]:


#Random Forest Model
RFC_Model = RandomForestClassifier()
RFC_Model.fit(X_train, y_train)
RFC_Predict = RFC_Model.predict(X_valid)
RFC_Accuracy = accuracy_score(y_valid, RFC_Predict)
print("Accuracy: " + str(RFC_Accuracy))
print("confusion matrix")
print(confusion_matrix(RFC_Predict,y_valid))


# In[39]:


#Decision Tree Model
DT_Model = DecisionTreeClassifier()
DT_Model.fit(X_train, y_train)
DT_Predict = DT_Model.predict(X_valid)
DT_Accuracy = accuracy_score(y_valid, DT_Predict)
print("Accuracy: " + str(DT_Accuracy))
print("confusion matrix")
print(confusion_matrix(DT_Predict,y_valid))


# In[40]:


#Printing the decision tree obtained using the best performing model
estimator=RFC_Model.estimators_[5]


# In[41]:


from sklearn.tree import export_graphviz
#export as dot file
export_graphviz(estimator,
               out_file='decision.dot',
               feature_names = X_train.columns,
               class_names=str(y_train),
               rounded = True,proportion = False,
               precision = 2,filled = True)


# In[42]:


from IPython.display import Image
Image(filename='decision.png')


# In[43]:


#Performance
model_performance_accuracy = pd.DataFrame({'Model': ['LogisticRegression', 
                                                      'RandomForestClassifier', 
                                                      'DecisionTreeClassifier'],
                                            'Accuracy': [LR_Accuracy,
                                                         RFC_Accuracy,
                                                         DT_Accuracy]})
                                                      


# In[44]:


model_performance_accuracy.sort_values(by = "Accuracy", ascending = False)


# In[ ]:




