from django.urls import path
from . import views

urlpatterns = [
    path('', views.login_view, name='login'),
    path('register/', views.register_view, name='register'),
    path('logout/', views.logout_view, name='logout'),
    path('home/', views.index, name='index'),
    path('generate/', views.generate_logo, name='generate_logo'),
    path('compare/', views.compare_logos, name='compare_logos'),
]
