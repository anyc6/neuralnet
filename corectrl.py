from dataimport import *
from sheetsinterface import *  
from neuralnet import *
import yfinance as yf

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
  sheet = sheet("datatable")
  file_dict = main_import(sheet,["INCOME_STATEMENT","BALANCE_SHEET","CASH_FLOW"])
  main_export(sheet,file_dict)

  data = None
  labels = None

  # model = NN(n_features=2,n_classes=3,n_hidden=100)

  # model.fit(datapoints=data,labels=labels,reg=1e-3,epochs=5000,eta=1)

except Exception as e:
  print(e)