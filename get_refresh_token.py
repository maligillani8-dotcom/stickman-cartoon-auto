"""
Run ONCE on your own computer (after you create the YouTube channel):
    pip install google-auth-oauthlib
    python get_refresh_token.py client_secret.json
It opens a browser, you log in with the channel's Google account, and it prints the
refresh token. Put these 3 values in GitHub -> Settings -> Secrets:
    YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, YOUTUBE_REFRESH_TOKEN
"""
import sys
from google_auth_oauthlib.flow import InstalledAppFlow

flow = InstalledAppFlow.from_client_secrets_file(
    sys.argv[1], scopes=["https://www.googleapis.com/auth/youtube.upload"])
creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
print("\nCLIENT_ID     :", creds.client_id)
print("CLIENT_SECRET :", creds.client_secret)
print("REFRESH_TOKEN :", creds.refresh_token)
