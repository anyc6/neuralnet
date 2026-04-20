import os
import requests
import ast

#fetch api key environment variable
apikey = os.getenv("AV_API_KEY")

#core functions

#test whether value is integer/float/neither
def isnum(value):
  try:
    float(value)
    return True
  except ValueError:
    return False

#convert from .txt(string) to python dict
def tocode(data):
  return ast.literal_eval(data)

#read file (return .txt as string)
def readfile(file):
  rawdata = ""
  with open(f"/Users/andyalt/Desktop/python/datafiles/{file}") as f:
    rawdata += str(f.read())
  return rawdata

#update file with content
def writetofile(file,content):
  with open(f"/Users/andyalt/Desktop/python/datafiles/{file}", "w") as f:
    f.write(str(content))

#initialize file (with content)
def initializefile(filename,content):
  try:
    with open(f"/Users/andyalt/Desktop/python/datafiles/{filename}", "x") as f:
        f.write(content)
  except FileExistsError:
    return "File already exists!"

#find and replace all instance x with y in .txt file
def replace_in_txt(file,old,new):
  with open(f"/Users/andyalt/Desktop/python/datafiles/{file}", "r") as f:
    content = f.read()
  content = content.replace(old, new)
  with open(f"/Users/andyalt/Desktop/python/datafiles/{file}", "w") as f:
    f.write(content)

#set api call parameters (ticker, data label) as global variables
def set_param(ticker,label):
  global s_ticker
  global s_type
  s_ticker = ticker
  s_type = label
  return s_ticker, s_type
#KINDA OBSOLETE? (PENDING REMOVAL)

#fetch data using api call (HAS DAILY LIMIT)
def callapi(s_type,s_ticker,apikey):
  url = f'https://www.alphavantage.co/query?function={s_type}&symbol={s_ticker}&apikey={apikey}'
  r = requests.get(url)
  datadict = r.json()
  return datadict