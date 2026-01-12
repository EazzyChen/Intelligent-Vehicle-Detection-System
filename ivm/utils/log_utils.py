from ivm.models import Log

def log_event(level, message, module, user=None):
    try:
        Log.objects.create(
            level=level,
            message=message,
            module=module,
            user=user
        )
    except Exception as e:
        print(f"Failed to log {message}: {e}")