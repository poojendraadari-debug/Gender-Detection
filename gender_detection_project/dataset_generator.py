import pandas as pd
import random

male_names = [
    'Aarav', 'Vihaan', 'Aditya', 'Arjun', 'Krishna', 'Rohan',
    'Rahul', 'Karthik', 'Vikram', 'Suresh', 'Manoj', 'Rajesh',
    'Akhil', 'Sai', 'Teja', 'Pranav', 'Nikhil', 'Harsha',
    'Yash', 'Abhinav', 'Varun', 'Tarun', 'Rakesh', 'Surya'
]

female_names = [
    'Ananya', 'Saanvi', 'Priya', 'Kavya', 'Sneha', 'Pooja',
    'Divya', 'Swathi', 'Deepika', 'Keerthi', 'Harika', 'Nandini',
    'Aishwarya', 'Bhavya', 'Madhuri', 'Sravani', 'Meghana',
    'Siri', 'Lahari', 'Navya', 'Ramya', 'Shreya', 'Ishika'
]

data = []

for _ in range(2000):
    male = random.choice(male_names)
    female = random.choice(female_names)

    data.append([male, 'Male'])
    data.append([female, 'Female'])

random.shuffle(data)


df = pd.DataFrame(data, columns=['Name', 'Gender'])

print(df.head())

# Save dataset

df.to_csv('gender_dataset.csv', index=False)

print('Dataset generated successfully!')