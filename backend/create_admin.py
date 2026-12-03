import getpass
import sys

from pymongo.errors import PyMongoError

from services.auth import AuthError, create_user

name = input("Admin name: ").strip()
email = input("Admin email: ").strip()
password = getpass.getpass("Password (8 to 128 characters): ")
if password != getpass.getpass("Repeat the password: "):
    sys.exit("The passwords do not match.")

try:
    user = create_user(name, email, password, role="admin")
except AuthError as error:
    sys.exit(error.message)
except PyMongoError:
    sys.exit("Cannot reach MongoDB. Is it running?")
print(f"Created admin account for {user['email']}")