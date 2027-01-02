"""URL routes for the Overview app."""
from django.urls import path
from .overview_api import overview_api


urlpatterns = [
    path("overview/", overview_api, name="overview-api")
]