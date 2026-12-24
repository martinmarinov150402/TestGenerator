import re

class LatexTokenizer:

    PATTERN = re.compile(
        r"""
        \\[a-zA-Z]+[*]?     
        |\\[^a-zA-Z]      
        |[a-zA-Z]+            
        |\d+(?:\.\d+)?        
        |[^\s]                
        """,
        re.VERBOSE
    )

    def tokenize(self, text: str) -> list[str]:
        return self.PATTERN.findall(text)