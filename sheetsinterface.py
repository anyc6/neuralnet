import gspread
from google.oauth2.service_account import Credentials
from pyparsing import line

#credentials & authorization

scopes = ["https://www.googleapis.com/auth/spreadsheets"]
creds = Credentials.from_service_account_file("/Users/andyalt/Desktop/credentials.json", scopes=scopes)
client = gspread.authorize(creds)

#open spreadsheet

def open_sheet(name):
  sheet_id = "1bLGGdlbOYSSJATVmZKD_11ILIIge1q2LI0EG0ufDcDk"
  workbook = client.open_by_key(sheet_id)
  global sheet 
  sheet = workbook.worksheet(name)
  return sheet

#core functions

#locate cell by name
def find_cell(sheet,name):
  return sheet.find(name)

#update new row with most recent datapoint

#find row, col of cell by name
#LINEAGE: find_cell
def find_rowcol(sheet,name):
  cellx = find_cell(sheet,name)
  row = int(cellx.row)
  col = int(cellx.col)
  return row,col

#find empty row of given col
def find_recent(row,col):
  while True:
    while sheet.cell(row,col).value != None:
      row += 1
    return row