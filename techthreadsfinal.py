#TECH THREADS- OUTFIT MATCH (FULL STACK PROJECT)


#importing neccesary modules
import requests
import tkinter as tk
import sqlite3
from pytrends.request import TrendReq
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from sklearn.preprocessing import OneHotEncoder
import numpy as np
from pytrends.exceptions import TooManyRequestsError
import time
import math
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.activations import relu,linear
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.optimizers import Adam
import re
import difflib

#creating connector and cursor for given sql database
conn=sqlite3.connect('techthreadsfinal.db')
curr=conn.cursor()


#creating table with given set of fields
curr.executescript('''
    DROP TABLE IF EXISTS USERS;
                   
    CREATE TABLE IF NOT EXISTS USERS(
                   NO INTEGER,
                   LOCATION VARCHAR(128),
                   WEATHER INTEGER,
                   MOOD VARCHAR(128),
                   EVENT VARCHAR(128),
                   DRESS_TOP VARCHAR(128),
                   TYPE VARCHAR(128),
                   FABRIC VARCHAR(128),
                   COLOUR VARCHAR(128),
                   JEANS_SKIRT VARCHAR(128),
                   LENGTH VARCHAR(128),
                   TYPE_BOTTOM VARCHAR(128),
                   FABRIC_BOTTOM VARCHAR(128),
                   COLOUR_BOTTOM VARCHAR(128),
                   EMAIL VARCHAR(128),
                   MATCH_PERCENTAGE INTEGER,
                   CATEGORY VARCHAR(128)

                   );
'''
)


#to retrieve real-time temperature from Open Weather API based on inputed user's location
def api_temp(user_id):
    global curr 

    #fetching location from database for given user id
    curr.execute('SELECT LOCATION FROM USERS WHERE NO = ?', (user_id,))
    loc=curr.fetchone()[0]

    API_key = "bc63677d455d15df2bda4d5182015416"
    url = f"https://api.openweathermap.org/data/2.5/weather?q={loc}&appid={API_key}&units=metric"

    #parsing data retrived to return real-time temperature of given location
    res = requests.get(url)
    res.raise_for_status()
    data = res.json()
    temperature = data['main']['temp']
    return temperature

#to retrieve geocode from Open Cage Data API, for given user's location - geocoding
def geocode(user_id):
    global curr 

    #fetching user's location from database
    curr.execute('SELECT LOCATION FROM USERS WHERE NO = ?', (user_id,))
    loc=curr.fetchone()[0]

    API_key = "c6843e03c198458f91a1c00a594c2ba3"
    url = f"https://api.opencagedata.com/geocode/v1/json?q={loc}&key={API_key}"
    
    #parsing data to find country code for given location(ex: Dubai - AE, New York - US)
    res = requests.get(url)
    res.raise_for_status()
    data = res.json()
    geocode = data['results'][0]['components']['country_code'].upper()
    return geocode

#fetching all data from database for given user_id
def get_user_data(user_id):
    curr.execute('''
        SELECT MOOD, EVENT, WEATHER, DRESS_TOP, TYPE, FABRIC, COLOUR,
               JEANS_SKIRT, LENGTH, TYPE_BOTTOM, FABRIC_BOTTOM, COLOUR_BOTTOM
        FROM USERS WHERE NO = ?
    ''', (user_id,))
    
    return curr.fetchone()

#for ML fallback
def get_user_data_ml(user_id):
    curr.execute('''
        SELECT WEATHER, MOOD, EVENT, DRESS_TOP, TYPE, FABRIC, COLOUR, JEANS_SKIRT, LENGTH, TYPE_BOTTOM, COLOUR_BOTTOM, FABRIC_BOTTOM
    FROM USERS WHERE NO = ?
    ''', (user_id,))
    
    return curr.fetchone()

#generating keywords
def generate_keywords(mood, event, temp, outfit_keywords=None):

    #creating keywords list
    keywords = []

    #adding all possible combinations based on user's choices
    keywords.append(f"{mood} {event} outfit")
    keywords.append(f"{event} fashion")
    keywords.append(f"{event} wear")
    keywords.append(f"{mood} style")

    #adding weather keywords based on temperature
    if temp >= 24:
        keywords.append("summer fashion")
    elif 15 <= temp < 24:
        keywords.append("autumn fashion")
    elif 11 <= temp < 15:
        keywords.append("spring outfits")
    else:
        keywords.append("winter outfits")

    #even more keywords to broaden the search
    if outfit_keywords:
        for kw in outfit_keywords[:2]:  
            keywords.append(f"{kw} fashion")

    
    return keywords[:5]  

#ML fallback prediction in case Pytrends doesn't respond
def fallback(X_new, user_id):
    #fetching all user data
    curr.execute('''
        SELECT WEATHER, MOOD, EVENT, DRESS_TOP, TYPE, FABRIC, COLOUR,
               JEANS_SKIRT, LENGTH, TYPE_BOTTOM, COLOUR_BOTTOM, FABRIC_BOTTOM, MATCH_PERCENTAGE
        FROM USERS
    ''')
    
    data = curr.fetchall()
    #the input training set
    X_train_raw = np.array([row[:-1] for row in data], dtype=object)

    #the output training set
    Y_train = np.array([row[-1] for row in data], dtype=float)

    #only if training set has more than 2 training examples
    if len(X_train_raw)< 2:
        print("Not enough data for ML fallback.")
        return

    #encoding of categorical features
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_train = encoder.fit_transform(X_train_raw)
    X_new_encoded = encoder.transform([X_new])

    #building neural network model with layers
    tf.random.set_seed(1234)
    model = Sequential([
        Dense(120, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.1)),
        Dense(40, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.1)),
        Dense(1, activation='linear')
    ])
    #for losses/cost function and Adam for optimization
    model.compile(
        loss=tf.keras.losses.MeanSquaredError(),
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01)
    )

    #gradient descent
    model.fit(X_train, Y_train, epochs=200, verbose=0)

    #prediction of values
    predicted_percent = float(model.predict(X_new_encoded, verbose=0)[0][0])
    predicted_percent = round(predicted_percent, 1)

    #updating value in db
    curr.execute('UPDATE USERS SET MATCH_PERCENTAGE=? WHERE NO=?', (predicted_percent, user_id))
    conn.commit()

    print(f"ML Fallback predicted match %: {predicted_percent}")
    return predicted_percent


#loosely matching user's choices to top trending keywords in Google
def loose_overlap_score(outfit_kw, phrase):
    #loose match exact word overlap or fuzzy partial credit.
    outfit_kw = outfit_kw.lower()
    phrase = phrase.lower()

    #exact leyword matching
    outfit_parts = re.findall(r'\w+', outfit_kw)
    phrase_parts = re.findall(r'\w+', phrase)
    overlap = set(outfit_parts) & set(phrase_parts)
    if overlap:
        return 1.0  # full match

    #fuzzy keyword matching
    ratio = difflib.SequenceMatcher(None, outfit_kw, phrase).ratio()
    return ratio  #0-1 score

#calculating match percenatges
def calculate_match_percentage(user_id, code):
    #getting user data
    user_data_ml = get_user_data_ml(user_id)
    user_data = get_user_data(user_id)
    if not user_data:
        return 0, [], []

    mood, event, temperature, dress_top, type_, fabric, colour, \
    jeans_skirt, length, type_bottom, fabric_bottom, colour_bottom = user_data

    #outfit keywords
    if dress_top == "Dress":
        outfit_keywords = [dress_top, type_, fabric, colour]
    else:
        outfit_keywords = [dress_top, type_, fabric, colour,
                           jeans_skirt, type_bottom, fabric_bottom, colour_bottom, length]

    outfit_keywords = [kw.lower() for kw in outfit_keywords if kw and kw != "N/A"]

    trend_keywords = generate_keywords(mood, event, temperature, outfit_keywords)
    trend_keywords = [kw for kw in trend_keywords if kw and isinstance(kw, str)]

    pytrends = TrendReq(hl='en-' + code, tz=360, timeout=(10, 25))

    def safe_related_queries(batch_keywords):
        try:
            #for real time data - trending keywords in the last 3 months
            pytrends.build_payload(batch_keywords, geo=code, timeframe='today 3-m')
            return pytrends.related_queries()
        except TooManyRequestsError:
            #sleep for 60secs and then try again
            print("Rate limit hit. Waiting 60 seconds...")
            time.sleep(60)
            try:
                pytrends.build_payload(batch_keywords, geo=code, timeframe='today 3-m')
                return pytrends.related_queries()
            #fallback to the fallback
            except Exception as e:
                print(f"Second attempt failed: {e}. Using ML fallback.")
                pred = fallback(np.array(user_data_ml), user_id)
                return ("FALLBACK", pred if pred is not None else 50.0)
        except Exception as e:
            print(f"Google Trends failed: {e}. Using ML fallback.")
            pred = fallback(np.array(user_data_ml), user_id)
            return ("FALLBACK", pred if pred is not None else 50.0)

    def extract_terms(queries_dict):
        terms = set()
        if isinstance(queries_dict, dict):
            for kw, results in queries_dict.items():
                top_df = results.get('top')
                if top_df is not None and not top_df.empty:
                    for _, row in top_df.iterrows():
                        terms.add(row['query'].lower())
        return terms

    #collecting related terms
    related_terms = set()
    for keyword_list in [trend_keywords, outfit_keywords]:
        for i in range(0, len(keyword_list), 5):
            batch = keyword_list[i:i+5]
            res = safe_related_queries(batch)
            if isinstance(res, tuple) and res[0] == "FALLBACK":
                return res[1], [], []
            related_terms.update(extract_terms(res))

    #weighted matching for more accurate results
    weights = {
        'dress': 2,
        'fabric': 1.5,
        'length': 1,
        'default': 1
    }
    
    
    hot_fabrics = ["cotton", "linen", "chiffon", "rayon", "jersey", "silk"]
    cold_fabrics = ["wool", "velvet", "leather", "corduroy", "twill", "satin"]

    #finding matches
    matched_score = 0
    for kw in outfit_keywords:
        best_score = max([loose_overlap_score(kw, phrase) for phrase in related_terms] or [0])
        kw_lower = kw.lower()
        if 'dress' in kw_lower:
            w = weights['dress']
        elif kw_lower in hot_fabrics or kw_lower in cold_fabrics:
            w = weights['fabric']
        elif kw_lower in ['short','long','midi','mini','maxi']:
            w = weights['length']
        else:
            w = weights['default']
        matched_score += best_score * w

    #calculate match percenatges
    total_weight = sum(weights.values()) + (len(outfit_keywords) - 3)  
    match_percent = (matched_score / total_weight) * 100

    #in-case trending keywords doesn't consider optimum fabric choice based on weather, and a mild boost as well
    if event and event.lower() in ['party', 'wedding', 'date']:
        match_percent += 7
    if (temperature >= 24 and any(f in outfit_keywords for f in hot_fabrics)) or \
       (temperature <= 15 and any(f in outfit_keywords for f in cold_fabrics)):
        match_percent += 5

    for f in hot_fabrics:
        if f in outfit_keywords and temperature <= 10:
            match_percent -= 3
    for f in cold_fabrics:
        if f in outfit_keywords and temperature >= 28:
            match_percent -= 3

    #prevent negatives
    match_percent = round(max(match_percent, 0), 1)

    return match_percent, outfit_keywords, trend_keywords


#to find highest match percatge of given user based on all of user's tries
def highest_match():
    curr.execute('''
        SELECT * FROM USERS
        WHERE MATCH_PERCENTAGE = (
            SELECT MAX(MATCH_PERCENTAGE) FROM USERS
        )
    ''', )


    highest_match_percentage=curr.fetchone()

    return highest_match_percentage

#K-means clustering 
#random initialization of centroids
def kMeans_init_centroids(X, K):
    randidx = np.random.permutation(X.shape[0])
    centroids = X[randidx[:K]]
    
    return centroids

#finding closest centroids for each of the data points
def find_closest_centroids(X, centroids):
    K = centroids.shape[0]
    idx = np.zeros(X.shape[0], dtype=int)
    for i in range(len(X)):
        min_dist = float('inf')
        for j in range(K):
            dist = np.linalg.norm(X[i] - centroids[j]) # Euclidean distance
            if dist < min_dist:
                min_dist = dist
                idx[i] = j
    return idx

#moving centroids based on mean calculation in order to have proper grouos of clusters with continous iteration of process
def compute_centroids(X, idx, K):
    m, n = X.shape
    centroids = np.zeros((K, n))
    for k in range(K):
        points = X[idx == k]
        c = points.shape[0]
        if c > 0:
            centroids[k] = np.mean(points, axis=0)
        else:
            #if no points assigned
            centroids[k] = X[np.random.randint(0, m)]
    return centroids

#running K-means
def run_kMeans(X, initial_centroids, max_iters=10):
    m, n = X.shape
    K = initial_centroids.shape[0]
    centroids = initial_centroids
    previous_centroids = centroids    
    idx = np.zeros(m)
    for i in range(max_iters):
        print("K-Means iteration %d/%d" % (i, max_iters-1))
        idx = find_closest_centroids(X, centroids)
        centroids = compute_centroids(X, idx, K)
    
    print("Finished all K-Means iterations.")

    return centroids, idx

#tagging or naming clusters based on mean percentages as "Trendy" and "Non-Trendy"
def check(X, idx):
    categories = []
    cluster_means = {}
    for cluster_id in np.unique(idx):
        cluster_points = X[idx == cluster_id]
        cluster_means[cluster_id] = np.mean(cluster_points) if len(cluster_points) > 0 else 0
    #highest average will be the "Trendy" cluster
    trendy_cluster = max(cluster_means, key=cluster_means.get)
    curr.execute('''
        SELECT MATCH_PERCENTAGE FROM USERS
        WHERE MATCH_PERCENTAGE = (
            SELECT MAX(MATCH_PERCENTAGE) FROM USERS
        )
    ''')
    #assigning category
    for label in idx:
        categories.append("Trendy" if label == trendy_cluster else "Non Trendy")
    
    return categories

#suggestions based on clusters
def suggestions(user_id):
    #getting all data
    curr.execute('''
        SELECT * FROM USERS
        WHERE NO = ?
    ''', (user_id,))

    data=curr.fetchone()

    no,location,weather,mood,event,dress_top,types,fabric,colour,jeans_skirt,lenth,type_bottom,fabric_bottom,colour_bottom,email,match_percentage,category=data

    #if not trendy suggestion given based on mismatch of trendies categories with basline similarities
    if category=="Non Trendy":
        curr.execute('''
            SELECT *
            FROM USERS
            WHERE CATEGORY = ? 
            AND MOOD = ? 
            AND EVENT = ? 
            AND JEANS_SKIRT = ? 
            AND LOCATION = ? 
            AND DRESS_TOP = ?
            ORDER BY MATCH_PERCENTAGE DESC
            LIMIT 1
        ''', ("Trendy", mood, event, jeans_skirt, location, dress_top))

        trendy=curr.fetchone()
        if trendy is None:
            return None  
        
        no1,location1,weather1,mood1,event1,dress_top1,types1,fabric1,colour1,jeans_skirt1,lenth1,type_bottom1,fabric_bottom1,colour_bottom1,email1,match_percentage1,category1=trendy

        #the suggestions
        swap=[]
        
        #swapping suggestions
        if(types1!=types):
            swap.append(f'Change Your Type of Dress/Top to {types1}')
        if(fabric1!=fabric):
            swap.append(f'Change Your Fabric to {fabric1}')
        if(colour1!=colour):
            swap.append(f'Change Your Colour to {colour1}')
        if(jeans_skirt=="Skirt"):
            if(type_bottom1!=type_bottom):
                swap.append(f'Change Your type of bottom to {type_bottom1}')
            if(fabric_bottom1!=fabric_bottom):
                swap.append(f'Change Your fabric of bottom to {fabric_bottom1}')
            if(colour_bottom1!=colour_bottom):
                    swap.append(f'Change Your colour of bottom to {colour_bottom1}')
        else:
            if(lenth1!=lenth):
                    swap.append(f'Change Your length of bottom to{lenth1}')
            if(type_bottom1!=type_bottom):
                    swap.append(f'Change Your type of bottom to {type_bottom1}')
            if(fabric_bottom1!=fabric_bottom):
                    swap.append(f'Change Your fabric of bottom to {fabric_bottom1}')
            if(colour_bottom1!=colour_bottom):
                    swap.append(f'Change Your colour of bottom to {colour_bottom1}')

        return swap
    #if trendy, and not highest percentage still relevant suggestions given
    else:
        curr.execute('SELECT MATCH_PERCENTAGE FROM USERS WHERE NO=?',(user_id,))
        trendy_match=curr.fetchone()[0]
        curr.execute('SELECT MAX(MATCH_PERCENTAGE) FROM USERS')
        highest=curr.fetchone()[0]
        if(trendy_match<highest):
            curr.execute('''
            SELECT *
            FROM USERS
            WHERE CATEGORY = ? 
            AND MOOD = ? 
            AND EVENT = ? 
            AND JEANS_SKIRT = ? 
            AND LOCATION = ? 
            AND DRESS_TOP = ?
            ORDER BY MATCH_PERCENTAGE DESC
            LIMIT 1
        ''', ("Trendy", mood, event, jeans_skirt, location, dress_top))

        
        trendy=curr.fetchone()
        if trendy is None:
            return None  
        
        no1,location1,weather1,mood1,event1,dress_top1,types1,fabric1,colour1,jeans_skirt1,lenth1,type_bottom1,fabric_bottom1,colour_bottom1,email1,match_percentage1,category1=trendy

        swap=[]
        
        if(types1!=types):
            swap.append(f'Change Your Type of Dress/Top to {types1}')
        if(fabric1!=fabric):
            swap.append(f'Change Your Fabric to {fabric1}')
        if(colour1!=colour):
            swap.append(f'Change Your Colour to {colour1}')
        if(jeans_skirt=="Skirt"):
            if(type_bottom1!=type_bottom):
                swap.append(f'Change Your type of bottom to {type_bottom1}')
            if(fabric_bottom1!=fabric_bottom):
                swap.append(f'Change Your fabric of bottom to {fabric_bottom1}')
            if(colour_bottom1!=colour_bottom):
                    swap.append(f'Change Your colour of bottom to {colour_bottom1}')
        else:
            if(lenth1!=lenth):
                    swap.append(f'Change Your length of bottom to{lenth1}')
            if(type_bottom1!=type_bottom):
                    swap.append(f'Change Your type of bottom to {type_bottom1}')
            if(fabric_bottom1!=fabric_bottom):
                    swap.append(f'Change Your fabric of bottom to {fabric_bottom1}')
            if(colour_bottom1!=colour_bottom):
                    swap.append(f'Change Your colour of bottom to {colour_bottom1}')

        return swap
    
#to send match percentage summary to user's entered email
def email_summary(email,user_id,temp,suggestion):
    highest=highest_match()
    #fetching match percentage that's calculated
    curr.execute('SELECT MATCH_PERCENTAGE FROM USERS WHERE NO = ?', (user_id,))
    
    match_percent=curr.fetchone()[0]
    text1="These Are The Suggestions For Higher Percentages: "
    if suggestion is None:
        text1=text1+"No Suggestions Available,Try Our Highest Percentages"
        for i in highest:
            text1=text1+f"\n-{i}"
    else:
        for i in suggestion:
            text1=text1+"\n-"+i

    #structured mail message created
    body=f'Temperature at Your Location: {temp}°C \nOutfit match percentage: {match_percent}%\nThank You For Using TechThreads.\n{text1}'
    
    msg=MIMEMultipart()
    msg['From']= "varsha6b@gmail.com"
    msg['To']= email
    msg['Subject']="Your Fashion Match Summary"
    msg.attach(MIMEText(body,'plain'))

    #accessing given SMTP server through TLS port(-587), connection created
    smtpObj=smtplib.SMTP("smtp.gmail.com",587)
    #conversation with server started
    smtpObj.ehlo()                                                 
    smtpObj.starttls()
    #login
    smtpObj.login("varsha6b@gmail.com","jgnaphadxowjyobt")
    #sending email..
    smtpObj.sendmail("varsha6b@gmail.com",email,msg.as_string())
    #logging out
    smtpObj.quit()

#creating frame that inherits properties of widget container tk.frame
class MyApp(tk.Frame):
    def __init__(self, root):
        super().__init__(root, bg="#fff0f5")
        #properties initialized
        self.root = root
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        


        self.pack(fill=tk.BOTH, expand=True)

        self.flow_branch = None
        self.bottom_branch = None

        self.colour1 = '#fff0f5'
        self.colour2 = '#444444'
        self.colour3 = 'WHITE'

        #at first page
        self.current_page_index = 0
        
        #a list of all pages in GUI framework
        self.pages = [self.location_page, self.mood_page,self.event_page,self. type,self.dress1,self.dress2,self.dress3,self.top1,self.top2,self.top3,self.bottom,self.jean1,self.jean2,self.jean3,self.jean4,self.skirt1,self.skirt2,self.skirt3,self.summary,self.end,self.end1]
        
        #to create page container an doager functions called
        self.create_page_container()
        self.create_pager()

        #calls first page
        self.pages[self.current_page_index]()  
    
    #to clear content in frame
    def clear_frame(self, frame):
        for child in frame.winfo_children():
            child.destroy()

    
    
    
    #creating page container, consist of all pages and content
    def create_page_container(self):
        #configuring it's properties, page container created inside main frame
        self.page_container = tk.Frame(self, bg=self.colour1)
        self.page_container.pack(fill=tk.BOTH, expand=True)
        self.page_container.columnconfigure(0, weight=1)
        self.page_container.rowconfigure(0, weight=0)
        self.page_container.rowconfigure(1, weight=1)
        #tk.label is for text like tk.frame is for frames
        self.title_label = tk.Label(self.page_container, bg=self.colour1, fg=self.colour2, font=('Segoe UI', 24))
        self.title_label.pack(pady=(20, 10))
        #content frame created inside page container
        self.content_frame = tk.Frame(self.page_container, bg=self.colour1)
        self.content_frame.pack(expand=True)

    #creating pager, for navigation
    def create_pager(self):
        #created inside main frame and properties configured
        self.pager = tk.Frame(self, bg=self.colour1, height=125)
        self.pager.pack(fill="x", pady=5) 
        self.pager.columnconfigure(0, weight=1)
        self.pager.columnconfigure(1, weight=1)
        self.pager.columnconfigure(2, weight=1)

    #change page algorithm
    def change_page(self, button):
        
        #initial user_id set to 0
        if not hasattr(self, "user_id"):
            self.user_id = 0  

        #page 1: location 
        if button == "Submit":
            location = self.location_entry.get()
            curr.execute('INSERT INTO USERS (NO, LOCATION) VALUES (?, ?)', (self.user_id, location))
            conn.commit()
            temp = api_temp(self.user_id)
            curr.execute('UPDATE USERS SET WEATHER = ? WHERE NO = ?', (temp, self.user_id))
            conn.commit()
            self.current_page_index += 1 #moving to nect page same logic used everywhere

        #page 2: mood
        elif self.current_page_index == self.pages.index(self.mood_page):
            curr.execute('UPDATE USERS SET MOOD = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index += 1

        #page 3: event
        elif self.current_page_index == self.pages.index(self.event_page):
            curr.execute('UPDATE USERS SET EVENT = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index += 1

        #page 4: dress or tops+bottoms
        elif self.current_page_index == self.pages.index(self.type):
            curr.execute('UPDATE USERS SET DRESS_TOP = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            if button == "Dress":
                self.current_page_index = self.pages.index(self.dress1)
            elif button == "Top+Bottoms":
                self.current_page_index = self.pages.index(self.top1)

        #dress flow
        elif self.current_page_index == self.pages.index(self.dress1):
            curr.execute('UPDATE USERS SET TYPE = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index = self.pages.index(self.dress2)

        elif self.current_page_index == self.pages.index(self.dress2):
            curr.execute('UPDATE USERS SET FABRIC = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index = self.pages.index(self.dress3)

        elif self.current_page_index == self.pages.index(self.dress3):
            curr.execute('''
                UPDATE USERS 
                SET COLOUR = ?, JEANS_SKIRT = ?, TYPE_BOTTOM = ?, FABRIC_BOTTOM = ?, COLOUR_BOTTOM = ?,LENGTH=?
                WHERE NO = ?
            ''', (button, "N/A", "N/A", "N/A", "N/A", "N/A", self.user_id,))
            conn.commit()
            self.current_page_index = self.pages.index(self.summary)

        #top flow
        elif self.current_page_index == self.pages.index(self.top1):
            curr.execute('UPDATE USERS SET TYPE = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index = self.pages.index(self.top2)

        elif self.current_page_index == self.pages.index(self.top2):
            curr.execute('UPDATE USERS SET FABRIC = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index = self.pages.index(self.top3)

        elif self.current_page_index == self.pages.index(self.top3):
            curr.execute('UPDATE USERS SET COLOUR = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index = self.pages.index(self.bottom)

        #page 11: pants or skirts
        elif self.current_page_index == self.pages.index(self.bottom):
            curr.execute('UPDATE USERS SET JEANS_SKIRT = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            if button == "Pants":
                self.current_page_index = self.pages.index(self.jean1)
            elif button == "Skirt":
                curr.execute('UPDATE USERS SET LENGTH = ? WHERE NO = ?', ("N/A", self.user_id))
                conn.commit()
                self.current_page_index = self.pages.index(self.skirt1)

        #pant/jeans flow
        elif self.current_page_index == self.pages.index(self.jean1):
            curr.execute('UPDATE USERS SET LENGTH = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index += 1

        elif self.current_page_index == self.pages.index(self.jean2):
            curr.execute('UPDATE USERS SET TYPE_BOTTOM = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index += 1

        elif self.current_page_index == self.pages.index(self.jean3):
            curr.execute('UPDATE USERS SET FABRIC_BOTTOM = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index += 1

        elif self.current_page_index == self.pages.index(self.jean4):
            curr.execute('UPDATE USERS SET COLOUR_BOTTOM = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index = self.pages.index(self.summary)

        #skirts flow
        elif self.current_page_index == self.pages.index(self.skirt1):
            curr.execute('UPDATE USERS SET TYPE_BOTTOM = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index += 1

        elif self.current_page_index == self.pages.index(self.skirt2):
            curr.execute('UPDATE USERS SET FABRIC_BOTTOM = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index += 1

        elif self.current_page_index == self.pages.index(self.skirt3):
            curr.execute('UPDATE USERS SET COLOUR_BOTTOM = ? WHERE NO = ?', (button, self.user_id))
            conn.commit()
            self.current_page_index = self.pages.index(self.summary)

        #page 19: summary for match percatge and email entry
        elif self.current_page_index == self.pages.index(self.summary) and button == "Email":
            email = self.email_entry.get()
            curr.execute('UPDATE USERS SET EMAIL = ? WHERE NO = ?', (email, self.user_id))
            conn.commit()
            temp=api_temp(self.user_id)
            suggestion = suggestions(self.user_id)
            email_summary(email,self.user_id,temp,suggestion)
            self.current_page_index = self.pages.index(self.end)

        #page 20/21: try again + show highest perctage option
        elif self.current_page_index == self.pages.index(self.end) or  self.current_page_index == self.pages.index(self.end1) :
            if button == "Yes":
                self.user_id+= 1
                self.current_page_index = 0
            elif button == "No":
                print("Done")
                conn.commit()
                return
            elif button=="Highest":
                self.current_page_index=self.pages.index(self.end1)
            

        self.pages[self.current_page_index]()

    #creating of all pages

    def location_page(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        #text
        tk.Label(
            self.content_frame,
            text="Welcome To Tech Threads - Outfit Match",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 14),
            wraplength=600,
            justify=tk.LEFT
        ).pack(pady=10,anchor="center")

        tk.Label(
            self.content_frame,
            text="Enter your location:",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        #tk.entry used for entry/typing 
        self.location_entry = tk.Entry(self.content_frame,justify='center')
        self.location_entry.pack()
        
        #tk.button is used to create buttons
        tk.Button(
            self.content_frame,
            text="Save Location",
            command=lambda: self.change_page("Submit"),     #invoked only when button is clicked
            bg=self.colour2,
            fg=self.colour3
        ).pack(pady=10,anchor="center")

    #simlar logic used for all pages

    def mood_page(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What Mood Are You in Today?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        moods = ["Happy", "Relaxed", "Energetic", "Confident", "Romantic", "Casual", "Professional", "Tired", "Adventurous", "Reserved"]
        
        for mood in moods:
            tk.Button(
                self.content_frame,
                text=mood,
                command=lambda b=mood: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def event_page(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What Event are you going for?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        events = ["Casual", "Work / Office", "Formal", "Party", "Date", "Wedding", "Outdoor", "Interview"]

        for event in events:
            tk.Button(
                self.content_frame,
                text=event,
                command=lambda b=event: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def type(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="Dress or Top+Bottoms?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        choices=['Dress', 'Top+Bottoms']

        for choice in choices:
            tk.Button(
                self.content_frame,
                text=choice,
                command=lambda b=choice: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def dress1(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What type of Dress",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        dress_types = ["A-line", "Bodycon", "Maxi", "Mini", "Wrap", "Sheath", "Shift", "Ballgown", "Sundress", "Cocktail"]

        for dress_type in dress_types:
            tk.Button(
                self.content_frame,
                text=dress_type,
                command=lambda b=dress_type: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def dress2(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What Fabric?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        fabrics = ["Cotton", "Silk", "Linen", "Polyester", "Wool", "Denim", "Chiffon", "Velvet", "Satin", "Leather"]

        for fabric in fabrics:
            tk.Button(
                self.content_frame,
                text=fabric,
                command=lambda b=fabric: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")
    
    def dress3(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What Colour?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        colours = ["Black", "White", "Red", "Blue", "Green", "Yellow", "Pink", "Purple", "Beige", "Brown", "Grey", "Orange"]

        for colour in colours:
            tk.Button(
                self.content_frame,
                text=colour,
                command=lambda b=colour: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")
    def top1(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)

        tk.Label(
            self.content_frame,
            text="What Type of Top?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        top_types = ["T-shirt", "Blouse", "Tank Top", "Crop Top", "Shirt", "Sweater", "Hoodie", "Cardigan", "Bodysuit", "Tube Top"]

        for top_type in top_types:
            tk.Button(
                self.content_frame,
                text=top_type,
                command=lambda b=top_type: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def top2(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What Fabric?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        fabrics = ["Cotton", "Linen", "Silk", "Satin", "Chiffon", "Polyester", "Rayon", "Denim", "Wool", "Jersey"]

        for fabric in fabrics:
            tk.Button(
                self.content_frame,
                text=fabric,
                command=lambda b=fabric: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")
    
    def top3(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What is the colour?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        colours = ["Black", "White", "Red", "Blue", "Green", "Yellow", "Pink", "Purple", "Beige", "Brown", "Grey", "Orange"]

        for colour in colours:
            tk.Button(
                self.content_frame,
                text=colour,
                command=lambda b=colour: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def bottom(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="Pants or Skirts?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        choices=['Pants','Skirt']

        for choice in choices:
            tk.Button(
                self.content_frame,
                text=choice,
                command=lambda b=choice: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")
    
    def jean1(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What Length of Pants?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        lengths = ["Full Length", "Ankle Length", "Cropped", "Capri", "Knee Length", "Shorts"]

        for length in lengths:
            tk.Button(
                self.content_frame,
                text=length,
                command=lambda b=length: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def jean2(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What Shape of Pant?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        types = ["Straight", "Wide-Leg", "Skinny", "Bootcut", "Tapered", "Cargo", "Flared", "Joggers", "Palazzo"]

        for type in types:
            tk.Button(
                self.content_frame,
                text=type,
                command=lambda b=type: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def jean3(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What is the Fabric?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        fabrics = ["Denim", "Cotton Blend", "Stretch Denim", "Polyester Blend", "Corduroy", "Twill", "Linen Blend", "Raw Denim"]

        for fabric in fabrics:
            tk.Button(
                self.content_frame,
                text=fabric,
                command=lambda b=fabric: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")
    
    def jean4(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What is the colour?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        colours = ["Blue", "Black", "Grey", "White", "Navy", "Light Blue", "Charcoal", "Beige", "Olive", "Brown"]

        for colour in colours:
            tk.Button(
                self.content_frame,
                text=colour,
                command=lambda b=colour: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def skirt1(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What Shape of Pant?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        types = ["A-line", "Pencil", "Mini", "Midi", "Maxi", "Wrap", "Pleated", "Skater", "Asymmetrical", "Tulip"]

        for type in types:
            tk.Button(
                self.content_frame,
                text=type,
                command=lambda b=type: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def skirt2(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What is the Fabric?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        fabrics = ["Cotton", "Denim", "Chiffon", "Silk", "Linen", "Wool", "Satin", "Polyester", "Corduroy", "Leather"]

        for fabric in fabrics:
            tk.Button(
                self.content_frame,
                text=fabric,
                command=lambda b=fabric: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")
    
    def skirt3(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="What is the colour?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        colours = ["Black", "White", "Red", "Pink", "Blue", "Beige", "Brown", "Green", "Yellow", "Purple"]
        for colour in colours:
            tk.Button(
                self.content_frame,
                text=colour,
                command=lambda b=colour: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

    def summary(self):
        match_percent=0
        #api_temp,geocode,calculate_match_percentage functions called
        try:
            temp = api_temp(self.user_id)
            code=geocode(self.user_id)
            match_percent,matched,trendy_keywords=calculate_match_percentage(self.user_id,code)
        #if pytrends doesn't work fallback called
        except Exception as e:
            print("Weather API failed/Trends Failed, using ML fallback:", e)
            match_percent = fallback(np.array(get_user_data_ml(self.user_id)), self.user_id)
            if match_percent is None or math.isnan(match_percent):
                match_percent = 50.0                                                                                #default value
                curr.execute('UPDATE USERS SET MATCH_PERCENTAGE = ? WHERE NO = ?', (match_percent, self.user_id))
                conn.commit()
            
        curr.execute('SELECT WEATHER FROM USERS WHERE NO=?',(self.user_id,))
        temp = curr.fetchone() [0]

        curr.execute('UPDATE USERS SET MATCH_PERCENTAGE = ? WHERE NO = ?', (match_percent, self.user_id))
        #to save changes
        conn.commit()

        curr.execute("SELECT NO, MATCH_PERCENTAGE FROM USERS")
        user_data = curr.fetchall()

        #seperate Id's and match percentages
        user_ids = [row[0] for row in user_data]
        X = np.array([row[1] for row in user_data]).reshape(-1, 1)

        #running K-means and grouping intp trendy and non trendy
        initial_centroids = kMeans_init_centroids(X,2)
        centroids, idx = run_kMeans(X, initial_centroids, max_iters=10)

        print("DEBUG: Assigning categories...")

        category = check(X, idx)

        print("DEBUG: Finished assigning categories.")

        print("DEBUG: Running suggestion queries...")

        #update the category field in db for each user
        for user_no, label in zip(user_ids, category):
            curr.execute('UPDATE USERS SET CATEGORY = ? WHERE NO = ?', (label, user_no))
        conn.commit()

        #suggestiosn
        suggestion = suggestions(self.user_id)
        text1="Try This For Higher Match: "
        #if no suggestions found
        if suggestion is None:
            print("No exact trendy match found — trying fallback search.")
            curr.execute('''
                SELECT *
                FROM USERS
                WHERE CATEGORY = "Trendy"
                ORDER BY MATCH_PERCENTAGE DESC
                LIMIT 1
            ''')
            trendy = curr.fetchone()
            #if trendy and highest percentage default case
            if trendy:
                text1=text1+"\nConsider using a top/bottom similar to our highest trending outfit."
                for i in trendy:
                    if i!="N/A":
                        text1 =text1+f"\n-{i}"
        #suggestions added
        else:
            for i in suggestion:
                text1=text1+"\n- "+i
        self.title_label.config(text="SUMMARY")
        self.clear_frame(self.content_frame)

        tk.Label(
            self.content_frame,
            text=text1,
            bg=self.colour1,
            fg=self.colour2,
            font=('Arial', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        tk.Label(
            self.content_frame,
            text=f'The Temperature in Current Location:{temp}°C\nMatch Percatge of User Outfit - {match_percent}%\nThis Summary Can be sent to Your Email. Thank You.',
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 14),
            wraplength=600,
            justify=tk.LEFT
        ).pack(pady=10,anchor="center")
        
        tk.Label(
            self.content_frame,
            text="Enter your email:",
            bg=self.colour1,
            fg=self.colour2,
            font=('Arial', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        self.email_entry = tk.Entry(self.content_frame)
        self.email_entry.pack()
        
        tk.Button(
            self.content_frame,
            text="Save email",
            command=lambda: self.change_page("Email"),
            bg=self.colour2,
            fg=self.colour3
        ).pack(pady=10,anchor="center")

    def end(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        tk.Label(
            self.content_frame,
            text="Email Sent",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 14),
            wraplength=600,
            justify=tk.LEFT
        ).pack(pady=10,anchor="center")

        tk.Label(
            self.content_frame,
            text="Would You like to try Again?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        ops=['Yes','No']

        for op in ops:
            tk.Button(
                self.content_frame,
                text=op,
                command=lambda b=op: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")
        tk.Button(
                self.content_frame,
                text="Highest Match Percentage",
                command=lambda: self.change_page("Highest"),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")
        
    def end1(self):
        self.title_label.config(text="TECH THREADS - OUTFIT MATCH")
        self.clear_frame(self.content_frame)
        
        highest=highest_match()
        tk.Label(
            self.content_frame,
            text=f'Highest Match Percentage:\n{highest}',
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 14),
            wraplength=600,
            justify=tk.LEFT
        ).pack(pady=10,anchor="center")

        tk.Label(
            self.content_frame,
            text="Would You like to try Again?",
            bg=self.colour1,
            fg=self.colour2,
            font=('Helvetica', 12)
        ).pack(pady=(20, 5),anchor="center")
        
        ops=['Yes','No']

        for op in ops:
            tk.Button(
                self.content_frame,
                text=op,
                command=lambda b=op: self.change_page(b),
                bg=self.colour2,
                fg=self.colour3
            ).pack(pady=10,anchor="center")

#__main__(outside class)
if __name__ == "__main__":
    #root window is created and properties configured
    root = tk.Tk()
    root.title("My App")
    root.geometry("700x600")
    root.resizable(False, False)
    app = MyApp(root)
    root.mainloop()#G