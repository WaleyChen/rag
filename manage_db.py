#!/usr/bin/env python3
"""
Database management script for the RAG system
"""

import subprocess
import sys
import time

def start_postgres():
    """Start PostgreSQL on port 5433"""
    print("Starting PostgreSQL on port 5433...")
    try:
        subprocess.Popen([
            "/opt/homebrew/opt/postgresql@15/bin/postgres",
            "-D", "/opt/homebrew/var/postgresql@15",
            "-p", "5433"
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)
        print("✅ PostgreSQL started successfully on port 5433")
        return True
    except Exception as e:
        print(f"❌ Error starting PostgreSQL: {e}")
        return False

def stop_postgres():
    """Stop PostgreSQL processes"""
    print("Stopping PostgreSQL...")
    try:
        subprocess.run(["pkill", "-f", "postgres.*5433"], check=False)
        time.sleep(1)
        print("✅ PostgreSQL stopped")
        return True
    except Exception as e:
        print(f"❌ Error stopping PostgreSQL: {e}")
        return False

def check_postgres():
    """Check if PostgreSQL is running"""
    try:
        result = subprocess.run([
            "/opt/homebrew/opt/postgresql@15/bin/psql",
            "-p", "5433",
            "-d", "rag_db",
            "-c", "SELECT 1;"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ PostgreSQL is running and accessible")
            return True
        else:
            print("❌ PostgreSQL is not accessible")
            return False
    except Exception as e:
        print(f"❌ Error checking PostgreSQL: {e}")
        return False

def main():
    if len(sys.argv) < 2:
        print("Usage: python manage_db.py [start|stop|check]")
        return
    
    command = sys.argv[1].lower()
    
    if command == "start":
        start_postgres()
    elif command == "stop":
        stop_postgres()
    elif command == "check":
        check_postgres()
    else:
        print("Invalid command. Use: start, stop, or check")

if __name__ == "__main__":
    main()
