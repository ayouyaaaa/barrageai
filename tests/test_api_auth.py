import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import jwt
from fastapi import HTTPException
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.exceptions import PyJWKClientConnectionError

from src.api.main import KEYCLOAK_AUDIENCE, KEYCLOAK_ISSUER, require_access_token


class TokenValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=2048,
        )
        cls.public_key = cls.private_key.public_key()

    def make_token(self, **claim_overrides):
        now = datetime.now(timezone.utc)
        claims = {
            "iss": KEYCLOAK_ISSUER,
            "aud": KEYCLOAK_AUDIENCE,
            "sub": "test-user",
            "iat": now,
            "exp": now + timedelta(minutes=5),
        }
        claims.update(claim_overrides)
        return jwt.encode(claims, self.private_key, algorithm="RS256")

    def use_test_signing_key(self):
        class TestJwksClient:
            def get_signing_key_from_jwt(self, _token: str) -> SimpleNamespace:
                if not _token:
                    raise AssertionError("Expected a JWT")
                return SimpleNamespace(key=TokenValidationTests.public_key)

        return patch("src.api.main.jwks_client", TestJwksClient())

    def test_valid_rs256_token_with_expected_claims_is_accepted(self):
        token = self.make_token()

        with self.use_test_signing_key():
            claims = require_access_token(token)

        self.assertEqual(claims["sub"], "test-user")

    def test_wrong_issuer_or_audience_is_rejected(self):
        for overrides in ({"iss": "https://wrong.example"}, {"aud": "wrong-api"}):
            with self.subTest(overrides=overrides):
                token = self.make_token(**overrides)
                with self.use_test_signing_key():
                    with self.assertRaises(HTTPException) as error:
                        require_access_token(token)

                self.assertEqual(error.exception.status_code, 401)

    def test_jwks_connection_failure_returns_service_unavailable(self):
        class OfflineJwksClient:
            def get_signing_key_from_jwt(self, _token: str) -> SimpleNamespace:
                if not _token:
                    raise AssertionError("Expected a JWT")
                raise PyJWKClientConnectionError("offline")

        with patch("src.api.main.jwks_client", OfflineJwksClient()):
            with self.assertRaises(HTTPException) as error:
                require_access_token(self.make_token())

        self.assertEqual(error.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
