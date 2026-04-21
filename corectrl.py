from dataimport import *
from sheetsinterface import *  
from neuralnet import *
import yfinance as yf
import time

#initialize google sheet (API CALL HAS LIM 60/MIN)
def sheet(name):
  return open_sheet(name)

def main_import(sheet,requestlist):
  #fetch ticker
  ticker = sheet.acell("A1").value

  #set up dictionary of requested files & filenames
  file_key = requestlist
  file_name_dict = dict()
  for key in file_key:
    file_name_dict[key] = f"{ticker}_{key}.txt"

  #request api call
  print("Call API? (Y to Confirm)")
  if input() == "Y":
    #api calls for all requests in file dictionary
    for key in file_key:
      writetofile(file_name_dict[key],str(callapi(key,ticker,apikey)))
      replace_in_txt(file_name_dict[key],'"',"'")

  #import file contents as python dictionary
  file_dict = dict()
  for key in file_name_dict.keys():
    file_dict[key] = tocode(str(readfile(file_name_dict[key])))
  
  return file_dict

def main_export(sheet,file_dict):
  #locate start codon *AUG, stop codon *TAG
  cAUG = sheet.find("*AUG")
  cTAG = sheet.find("*TAG")

  #define report timeframe
  reportframe = sheet.acell("B1").value

  #fetch cell labels in row
  labels = sheet.row_values(cAUG.row)
  labels.remove("*AUG") #remove row identifier (start codon *AUG)
  labels.remove("*TAG") #remove col identifier (stop codon *TAG)
  labelmap = map(lambda x: x.replace(" ","").split(","),labels)
  labellist = list(labelmap)
  datalist = list()

  datalist.append("*UAC")

  for item in labellist:
    label,category = item[0],item[1]
    data = file_dict[category][reportframe][0][label]
    if isnum(data):
      datalist.append(float(data))
    else:
      datalist.append(str(data))

  datalist.append("*AUC")

  rangeparam = f"{sheet.find("*UAC").address}:{sheet.find("*AUC").address}"

  sheet.update(range_name=rangeparam, values=[datalist])

try:
  # sheet = sheet("datatable")
  # file_dict = main_import(sheet,["INCOME_STATEMENT","BALANCE_SHEET","CASH_FLOW"])
  # main_export(sheet,file_dict)

  #,"AA","RIO","DAL","UAL","AMZN","TSLA","HD","FDX","UPS","PANW","CRWD"
  
  independents = ["LMT","RTX","XOM","CVX"]
  dependent = "AAPL"

  features = len(independents)

  model = NN(n_features=features,n_classes=1,n_hidden1=2*features,n_hidden2=3*features)

  lastdata = [0]
  lastprice = 0.00

  idx = 0

  while(True):

    data = list()
    stockd = yf.Ticker(dependent)
    price = stockd.info.get('currentPrice')

    #batch get
    #stocks = yf.tickers("LMT RTX XOM CVX")

    for item in independents:
      stock = yf.Ticker(item)
      data.append(stock.info.get('currentPrice'))

    try:
      deltaDataArray = np.array(data) - np.array(lastdata)
      deltaPrice = price - lastprice
    except Exception as e:
      deltaDataArray = np.array(data)
      deltaPrice = price
      print(e)

    print(" ")
    #print(data)
    #print(price)
    print(" ")

    lastdata = data.copy()
    lastprice = price

    if idx != 0:

      x = deltaDataArray.reshape(1, -1)
      y = np.array([[deltaPrice]])

      model.fit(datapoints=x,actual=y,reg=1e-3,epochs=1,eta=0.001,idx=idx)

      print("prediction: ", model.predict(deltaDataArray.reshape(1, -1)))
      print("actual: ", deltaPrice)

    idx += 1

except Exception as e:
  print(e)