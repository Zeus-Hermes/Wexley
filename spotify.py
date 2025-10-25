"""
Spotify control tool
"""

import logging
import spotipy
from spotipy.oauth2 import SpotifyOAuth

logger = logging.getLogger(__name__)


class SpotifyTool:
    """Control Spotify playback"""

    def __init__(self, client_id: str, client_secret: str):
        """Initialize Spotify client with OAuth"""
        self.sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri='http://127.0.0.1:8888/callback',
            scope='user-modify-playback-state user-read-playback-state user-read-currently-playing',
            cache_path='.spotify_cache'
        ))
        logger.info("Spotify tool initialized")

    def play(self, query: str = None) -> dict:
        """
        Play music on Spotify - searches tracks, playlists, and albums
        Returns: dict with 'ok' status and 'message'
        """
        try:
            if not query:
                # Resume playback
                self.sp.start_playback()
                return {'ok': True, 'message': 'Resuming playback'}

            # Clean up the query
            query = query.lower().strip()

            # Remove common filler words but keep important context
            query = query.replace('my ', '')
            query = query.replace('the ', '')
            query = query.replace('on spotify', '')
            query = query.strip()

            logger.info(f"Searching Spotify for: {query}")

            # SMART SEARCH: Try playlists first if "playlist" is mentioned
            if 'playlist' in query:
                # Remove the word "playlist" from search
                search_query = query.replace('playlist', '').strip()

                # Search playlists
                results = self.sp.search(q=search_query, type='playlist', limit=5)

                if results and results.get('playlists') and results['playlists'].get('items'):
                    playlists = results['playlists']['items']
                    # Use first match
                    playlist = playlists[0]
                    self.sp.start_playback(context_uri=playlist['uri'])
                    logger.info(f"Playing playlist: {playlist['name']}")
                    return {'ok': True, 'message': f"Playing {playlist['name']} playlist"}

            # FALLBACK: Search everything (tracks, albums, playlists)
            results = self.sp.search(q=query, type='track,album,playlist', limit=3)

            # Try tracks first (most common)
            if results.get('tracks') and results['tracks'].get('items'):
                track = results['tracks']['items'][0]
                self.sp.start_playback(uris=[track['uri']])
                logger.info(f"Playing track: {track['name']} by {track['artists'][0]['name']}")
                return {'ok': True, 'message': f"Playing {track['name']} by {track['artists'][0]['name']}"}

            # Try playlists
            if results.get('playlists') and results['playlists'].get('items'):
                playlist = results['playlists']['items'][0]
                self.sp.start_playback(context_uri=playlist['uri'])
                logger.info(f"Playing playlist: {playlist['name']}")
                return {'ok': True, 'message': f"Playing {playlist['name']} playlist"}

            # Try albums
            if results.get('albums') and results['albums'].get('items'):
                album = results['albums']['items'][0]
                self.sp.start_playback(context_uri=album['uri'])
                logger.info(f"Playing album: {album['name']}")
                return {'ok': True, 'message': f"Playing {album['name']} album"}

            # Nothing found
            logger.warning(f"No results found for: {query}")
            return {'ok': False, 'message': f"Couldn't find '{query}'. Try being more specific?"}

        except Exception as e:
            logger.error(f"Spotify play error: {e}")
            return {'ok': False, 'message': f"Spotify's being a pain: {str(e)}"}

    def pause(self) -> dict:
        """Pause playback"""
        try:
            self.sp.pause_playback()
            return {'ok': True, 'message': 'Paused'}
        except Exception as e:
            logger.error(f"Spotify pause error: {e}")
            return {'ok': False, 'message': f"Couldn't pause: {str(e)}"}

    def skip(self) -> dict:
        """Skip to next track"""
        try:
            self.sp.next_track()
            return {'ok': True, 'message': 'Skipped'}
        except Exception as e:
            logger.error(f"Spotify skip error: {e}")
            return {'ok': False, 'message': f"Couldn't skip: {str(e)}"}

    def get_current_track(self) -> dict:
        """Get currently playing track"""
        try:
            current = self.sp.current_playback()

            if not current or not current.get('item'):
                return {'ok': False, 'message': "Nothing's playing right now"}

            track = current['item']
            artist = track['artists'][0]['name'] if track.get('artists') else 'Unknown'

            return {
                'ok': True,
                'message': f"Playing {track['name']} by {artist}",
                'data': {
                    'name': track['name'],
                    'artist': artist,
                    'album': track.get('album', {}).get('name', 'Unknown')
                }
            }
        except Exception as e:
            logger.error(f"Spotify current track error: {e}")
            return {'ok': False, 'message': f"Couldn't check: {str(e)}"}