from django.apps import AppConfig

class IvmConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'ivm'

    def ready(self):
        import ivm.signals
