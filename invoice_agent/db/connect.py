import os
import locale
import sys

# Set locale BEFORE importing psycopg2
##locale.setlocale(locale.LC_ALL, 'en_US.UTF-8')
#os.environ["PGCLIENTENCODING"] = "UTF8"

import psycopg2

print("psycopg2 version:", psycopg2.__version__)
print("System encoding:", sys.getdefaultencoding())
print("File system encoding:", sys.getfilesystemencoding())
print("Locale:", locale.getpreferredencoding())

connection = psycopg2.connect(
    database="invoice_agent_db",
    user="invoice_agent",
    password="password",
    host="localhost",
    port=5433,
    client_encoding='UTF8'  # Explicitly set client encoding
)

cursor = connection.cursor()
cursor.execute("SELECT 1;")
record = cursor.fetchall()

print("Data from Database:- ", record)

cursor.close()
connection.close()