import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
base=os.path.dirname(os.path.abspath(__file__))
path=os.path.join(base,'Unemployment in India.csv')
output=os.path.join(base,'outputs')
os.makedirs(output,exist_ok=True)
df=pd.read_csv(path,skipinitialspace=True)
df=df.rename(columns={
    'Estimated Unemployment Rate (%)':'Unemployment Rate',
    'Estimated Employed':'Employed',
    'Estimated Labour Participation Rate (%)':'Labour Participation Rate'
})
df=df.dropna(subset=['Date','Region','Area','Unemployment Rate'])
df['Date']=pd.to_datetime(df['Date'].astype(str).str.strip(),dayfirst=True,errors='coerce')
df=df.dropna(subset=['Date'])
df=df[df['Frequency'].str.strip().eq('Monthly')]
df['Year']=df['Date'].dt.year
df['Month']=df['Date'].dt.month
df['MonthName']=df['Date'].dt.strftime('%b')
full=df.groupby('Date',as_index=False)['Unemployment Rate'].mean()
area=df.groupby(['Date','Area'],as_index=False)['Unemployment Rate'].mean()
month_order=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
season=df.groupby('MonthName',as_index=False)['Unemployment Rate'].mean().set_index('MonthName').reindex(month_order).reset_index()
pre_covid=df[df['Date']<'2020-03-01']
covid=df[(df['Date']>='2020-03-01')&(df['Date']<='2020-06-30')]
compare=(pd.concat([
    pre_covid.assign(Period='Pre-Covid'),
    covid.assign(Period='Covid')
]).groupby(['Period','Area'],as_index=False)['Unemployment Rate'].mean())
region_avg=df.groupby('Region',as_index=False)['Unemployment Rate'].mean().sort_values('Unemployment Rate',ascending=False).head(10)
plt.figure(figsize=(10,6))
sns.lineplot(data=full,x='Date',y='Unemployment Rate',marker='o')
plt.title('Average Monthly Unemployment Rate')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.tight_layout()
plt.savefig(os.path.join(output,'unemployment_trend_national.png'))
plt.close()
plt.figure(figsize=(10,6))
sns.lineplot(data=area,x='Date',y='Unemployment Rate',hue='Area',marker='o')
plt.title('Urban vs Rural Unemployment Trend')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.legend(title='Area')
plt.tight_layout()
plt.savefig(os.path.join(output,'unemployment_trend_by_area.png'))
plt.close()
plt.figure(figsize=(10,6))
sns.barplot(data=compare,x='Area',y='Unemployment Rate',hue='Period')
plt.title('Covid Impact on Unemployment by Area')
plt.xlabel('Area')
plt.ylabel('Average Unemployment Rate (%)')
plt.tight_layout()
plt.savefig(os.path.join(output,'covid_impact.png'))
plt.close()
plt.figure(figsize=(10,6))
sns.barplot(data=season,x='MonthName',y='Unemployment Rate',order=month_order)
plt.title('Seasonal Unemployment Patterns')
plt.xlabel('Month')
plt.ylabel('Average Unemployment Rate (%)')
plt.tight_layout()
plt.savefig(os.path.join(output,'seasonal_pattern_by_month.png'))
plt.close()
plt.figure(figsize=(10,6))
sns.barplot(data=region_avg,x='Unemployment Rate',y='Region',color='#4c72b0')
plt.title('Top 10 Regions by Average Unemployment Rate')
plt.xlabel('Average Unemployment Rate (%)')
plt.ylabel('Region')
plt.tight_layout()
plt.savefig(os.path.join(output,'top_regions_unemployment.png'))
plt.close()